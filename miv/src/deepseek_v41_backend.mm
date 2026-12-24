#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "nvme_kv_tier.h"
#include "omlx_m5/deepseek_v41_backend.h"
#include "omlx_m5/deepseek_v41_context_copy.h"

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/deepseek_v41_mivt.h"
#include "omlx_m5/deepseek_v41_runtime_policy.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/position_sampling.h"
#include "omlx_m5/uma_memory_arbiter.h"
#include "omlx_m5/vision.h"
#include "spec_controller.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace omlx::m5::dsv41 {
namespace {

using Json = nlohmann::json;

// ---------------------------------------------------------------------------
// Host-side parameter structs matching Metal shaders bit-for-bit
// ---------------------------------------------------------------------------

struct Dsv41EmbedParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t dim = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t hc_mult = 0;
  std::uint32_t init_pre_mix = 0;
};

struct Dsv41EmbedDirectParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t dim = 0;
  std::uint32_t hc_mult = 0;
  std::uint32_t is_f32 = 0;
  std::uint32_t init_pre_mix = 0;
};

struct Dsv41HcMixProjParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t mix_hc = 0;
  std::uint32_t hc_dim = 0;
  float norm_eps = 0.0F;
};

struct Dsv41HcSplitParamsHost {
  std::uint32_t n = 0;
  std::uint32_t hc_mult = 0;
  std::uint32_t sinkhorn_iters = 0;
  float eps = 0.0F;
};

struct Dsv41HcMixParamsHost {
  std::uint32_t n = 0;
  std::uint32_t d = 0;
  std::uint32_t hc_mult = 0;
};

struct Dsv41HcPreRmsParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t dim = 0;
  std::uint32_t hc_mult = 0;
  std::uint32_t write_bf16 = 0;
  float eps = 0.0F;
};

struct Dsv41RmsNormParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t dim = 0;
  std::uint32_t write_bf16 = 0;
  float eps = 0.0F;
};

struct Dsv41QuantA8ParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t k_dim = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t mp = 0;
};

struct Dsv41Q8GemvParamsHost {
  std::uint32_t n_per_group = 0;
  std::uint32_t group_in = 0;
  std::uint32_t o_groups = 0;
  std::uint32_t groups_per_row = 0;
  std::uint32_t q8_out_k = 0;
};

struct Dsv41Q8SmallMNaxParamsHost {
  std::uint32_t n_per_group = 0;
  std::uint32_t group_in = 0;
  std::uint32_t o_groups = 0;
  std::uint32_t groups_per_row = 0;
  std::uint32_t q8_out_k = 0;
  std::uint32_t rows = 0;
  std::uint32_t y_stride = 0;
  std::uint32_t split_k = 1;
};

struct Dsv41Mivfp4SmallMNaxParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t bn = 16;
  std::uint32_t padded_n = 0;
  std::uint32_t rows = 0;
  std::uint32_t split_k = 1;
};

struct Dsv41Mivfp4SwigluSmallMNaxParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t bn = 16;
  std::uint32_t padded_n = 0;
  std::uint32_t rows = 0;
  std::uint32_t split_k = 1;
  float swiglu_limit = 10.0F;
};

struct Dsv41SplitKReduceParamsHost {
  std::uint32_t count = 0;
  std::uint32_t split_k = 1;
};

struct Dsv41SplitKReduceSwigluParamsHost {
  std::uint32_t count = 0;
  std::uint32_t split_k = 1;
  float swiglu_limit = 10.0F;
};

struct Dsv41Q8SmallMParamsHost {
  std::uint32_t n_per_group = 0;
  std::uint32_t group_in = 0;
  std::uint32_t o_groups = 0;
  std::uint32_t groups_per_row = 0;
  std::uint32_t q8_out_k = 0;
  std::uint32_t rows = 0;
  std::uint32_t y_stride = 0;
};

struct Dsv41Q8GemmParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t n = 0;
  std::uint32_t k_in = 0;
  std::uint32_t group_k = 0;
  std::uint32_t mp = 0;
  std::uint32_t y_stride = 0;
  std::uint32_t o_groups = 0;
  std::uint32_t write_mask = 1U;
};

struct Dsv41Mivfp4GemvParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t bn = 16;
  std::uint32_t padded_n = 0;
};

struct Dsv41Mivfp4RopeParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t bn = 16;
  std::uint32_t padded_n = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t pos = 0;
};

struct Dsv41RmsNormRopeParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t dim = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t start_pos = 0;
  float eps = 1e-6F;
  std::uint32_t use_pos_buf = 0;
};

struct Dsv41Mivfp4SmallMParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t bn = 16;
  std::uint32_t padded_n = 0;
  std::uint32_t rows = 0;
};

struct Dsv41Mivfp4SwigluSmallMParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t bn = 16;
  std::uint32_t padded_n = 0;
  std::uint32_t rows = 0;
  float swiglu_limit = 10.0F;
};

struct Dsv41HcSplitSinkhornSplitKParamsHost {
  std::uint32_t n = 0;
  std::uint32_t hc_mult = 0;
  std::uint32_t mix_hc = 0;
  std::uint32_t hc_dim = 0;
  std::uint32_t sinkhorn_iters = 0;
  float eps = 0.0F;
  float norm_eps = 0.0F;
};

struct Dsv41HcPostVec4ParamsHost {
  std::uint32_t n = 0;
  std::uint32_t d = 0;
  std::uint32_t hc_mult = 0;
};

struct Dsv41HcPostCollapseParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t dim = 0;
  std::uint32_t hc_mult = 0;
  std::uint32_t has_x_sub_add = 0;
  float eps = 0.0F;
};

struct DeferredHcPre {
  const void *fn = nullptr;
  const void *scale = nullptr;
  const void *base = nullptr;
};

struct W4A8LinearParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t mp = 0;
  std::uint32_t rows = 0;
  std::uint32_t padded_n = 0;
  std::uint32_t row_offset = 0;
  std::uint32_t out_stride = 0;
  std::uint32_t reserved = 0;
};

struct Dsv41DirectLinearParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t is_f32 = 0;
  float out_scale = 1.0F;
};

struct Dsv41RopePosParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t heads = 1;
  std::uint32_t stride = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t inverse = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t use_pos_buf = 0;
};

struct Dsv41WindowKvWriteParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t head_dim = 0;
  std::uint32_t win_size = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t stride_t = 0;
};

struct Dsv41CompressorPoolParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t head_dim = 0;
  std::uint32_t ratio = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t new_latents = 0;
};

struct Dsv41CompressKvStoreParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t new_latents = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t prev_compress_len = 0;
  std::uint32_t max_compress_len = 0;
  std::uint32_t is_fp4 = 1;
  std::uint32_t record_bytes = 0;
};

struct Dsv41IndexerKStoreParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t new_latents = 0;
  std::uint32_t ihd = 0;
  std::uint32_t prev_compress_len = 0;
  std::uint32_t max_compress_len = 0;
};

struct Dsv41IndexerScoreParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t total_c = 0;
  std::uint32_t inh = 0;
  std::uint32_t ihd = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t ratio = 1;
  std::uint32_t max_compress_len = 0;
  std::uint32_t full_c_stride = 0;
};

struct Dsv41IndexerScoreNaxParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t total_c = 0;
  std::uint32_t score_cols = 0;
  std::uint32_t inh = 0;
  std::uint32_t ihd = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t ratio = 1;
  std::uint32_t max_compress_len = 0;
  std::uint32_t use_cand_ids = 0;
  std::uint32_t topk_blocks = 0;
  std::uint32_t block_size = 8;
};

struct Dsv41IndexerCandParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t total_c = 0;
  std::uint32_t ratio = 1;
  std::uint32_t start_pos = 0;
  std::uint32_t topk_blocks = 0;
  std::uint32_t block_size = 8;
  std::uint32_t cand_stride = 0;
};

struct Dsv41IndexerTopkParamsHost {
  std::uint32_t rows = 1;
  std::uint32_t total_c = 0;
  std::uint32_t score_cols = 0;
  std::uint32_t topk = 0;
  std::uint32_t ratio = 1;
  std::uint32_t start_pos = 0;
  std::uint32_t seq_len = 1;
  std::uint32_t use_cand_mask = 0;
  std::uint32_t cand_stride = 0;
  std::uint32_t use_compact_cands = 0;
  std::uint32_t topk_blocks = 0;
  std::uint32_t block_size = 8;
};

struct Dsv41Csa2AttnParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t win_size = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t comp_k = 0;
  std::uint32_t max_compress_len = 0;
  std::uint32_t is_fp4 = 1;
  std::uint32_t record_bytes = 0;
  std::uint32_t disable_sink = 0;
  std::uint32_t inverse_rope = 1;
  float softmax_scale = 1.0F;
  std::uint32_t win_floor_pos = 0U;
};

struct Dsv41MoeGateParamsHost {
  std::uint32_t n = 0;
  std::uint32_t num_experts = 0;
  std::uint32_t top_k = 0;
  std::uint32_t score_func_id = 2;
  std::uint32_t norm_topk_prob = 1;
  std::uint32_t has_image_mask = 0;
  float gate_temp = 1.0F;
  float route_scale = 1.0F;
};

struct Dsv41SwigluParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t inter_dim = 0;
  std::uint32_t has_row_weight = 0;
  float swiglu_limit = 10.0F;
};

struct Dsv41VerifyBucketParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t num_experts = 0;
  std::uint32_t top_k = 0;
  std::uint32_t bm = 8;
  std::uint32_t gu_grid_x = 1;
  std::uint32_t dn_grid_x = 1;
  std::uint32_t multi_dn_grid_x = 0;
};

struct Dsv41WxA8BucketParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t num_experts = 0;
  std::uint32_t top_k = 0;
  std::uint32_t hot_threshold = 32;
  std::uint32_t hetero_enabled = 1;
  std::uint32_t gu_grid_x = 1;
  std::uint32_t dn_grid_x = 1;
};

struct MivtRhtToA8ParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t k_dim = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t mp = 0;
  std::uint32_t has_norm = 0;
  std::uint32_t has_isign = 1;
  std::uint32_t isign_stride_bytes = 0;
  float eps = 1.0e-20F;
};

struct MivtRmsRht64ParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t k_dim = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t has_norm = 0;
  std::uint32_t has_isign = 1;
  std::uint32_t isign_stride_bytes = 0;
  float eps = 1.0e-20F;
};

struct MivtDecodeGateUpParamsHost {
  std::uint32_t num_active = 0;
  std::uint32_t nt = 0;
  std::uint32_t kt = 0;
  std::uint32_t kt_groups = 0;
  std::uint32_t n_dim = 0;
  std::uint32_t padded_k = 0;
  alignas(8) std::uint64_t expert_stride_u32 = 0;
  std::uint32_t osign_stride_bytes = 0;
  std::uint32_t w2_isign_stride_bytes = 0;
  std::uint32_t inter_blocks = 0;
  float swiglu_limit = 10.0F;
};

struct MivtDecodeDownParamsHost {
  std::uint32_t top_k = 0;
  std::uint32_t nt = 0;
  std::uint32_t kt = 0;
  std::uint32_t kt_groups = 0;
  std::uint32_t n_dim = 0;
  std::uint32_t padded_k = 0;
  alignas(8) std::uint64_t expert_stride_u32 = 0;
  std::uint32_t osign_stride_bytes = 0;
  std::uint32_t mid_xsum_blocks = 0;
  std::uint32_t has_shared = 1;
  std::uint32_t has_residual = 0;
};

struct MivtVerifyGemmParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t n_tiles_n = 0;
  std::uint32_t kt_groups = 0;
  alignas(8) std::uint64_t expert_stride_u32 = 0;
  std::uint32_t osign_stride_bytes = 0;
  std::uint32_t w2_isign_stride_bytes = 0;
  std::uint32_t inter_blocks = 0;
  std::uint32_t total_tiles = 0;
  std::uint32_t has_route_weights = 1;
  float swiglu_limit = 10.0F;
};

struct MivtWxA8GemmParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t mp = 0;
  std::uint32_t mid_mp = 0;
  std::uint32_t n_tiles_n = 0;
  std::uint32_t kt_groups = 0;
  alignas(8) std::uint64_t expert_stride_u32 = 0;
  std::uint32_t osign_stride_bytes = 0;
  std::uint32_t w2_isign_stride_bytes = 0;
  std::uint32_t total_tiles = 0xFFFFFFFFU;
  std::uint32_t has_route_weights = 1;
  float swiglu_limit = 10.0F;
};

struct MivtReduceTokensParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t top_k = 0;
  std::uint32_t n_dim = 0;
  std::uint32_t has_shared = 1;
  std::uint32_t has_residual = 0;
};

struct Dsv41CollapseRmsParamsHost {
  std::uint32_t out_rows = 0;
  std::uint32_t total_rows = 0;
  std::uint32_t dim = 0;
  std::uint32_t hc_mult = 0;
  std::uint32_t use_row_indices = 0;
  float eps = 1.0e-20F;
};

struct Dsv41CopyParamsHost {
  std::uint32_t count = 0;
};

struct Dsv41ArgmaxParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t vocab = 0;
};

struct Dsv41Mivfp4SwigluGemvParamsHost {
  std::uint32_t n = 0;
  std::uint32_t k = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t bn = 0;
  std::uint32_t padded_n = 0;
  float swiglu_limit = 10.0F;
};

struct Dsv41Csa2SplitKvParamsHost {
  std::uint32_t bsz = 1;
  std::uint32_t seq_len = 1;
  std::uint32_t heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rope_dim = 0;
  std::uint32_t win_size = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t comp_k = 0;
  std::uint32_t max_compress_len = 0;
  std::uint32_t is_fp4 = 1;
  std::uint32_t record_bytes = 0;
  std::uint32_t disable_sink = 0;
  std::uint32_t inverse_rope = 1;
  std::uint32_t num_splits = 8;
  float softmax_scale = 1.0F;
  std::uint32_t win_floor_pos = 0U;
};

struct Dsv41MivtRowExactGateUpParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t top_k = 0;
  std::uint32_t nt = 0;
  std::uint32_t kt_groups = 0;
  std::uint32_t n_dim = 0;
  std::uint32_t padded_k = 0;
  std::uint64_t expert_stride_u32 = 0;
  std::uint32_t osign_stride_bytes = 0;
  std::uint32_t w2_isign_stride_bytes = 0;
  std::uint32_t inter_blocks = 0;
  std::uint32_t fmt13_id = 0;
  float swiglu_limit = 10.0F;
};

struct Dsv41MivtRowExactDownParamsHost {
  std::uint32_t rows = 0;
  std::uint32_t top_k = 0;
  std::uint32_t nt = 0;
  std::uint32_t kt_groups = 0;
  std::uint32_t n_dim = 0;
  std::uint32_t padded_k = 0;
  std::uint64_t expert_stride_u32 = 0;
  std::uint32_t osign_stride_bytes = 0;
  std::uint32_t mid_xsum_blocks = 0;
  std::uint32_t fmt2_id = 0;
  std::uint32_t has_shared = 1;
  std::uint32_t has_residual = 0;
};

struct Dsv41MarkovGatherParamsHost {
  std::uint32_t rank = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t step_idx = 0;
};

struct Dsv41MarkovAddArgmaxParamsHost {
  std::uint32_t vocab = 0;
  std::uint32_t step_idx = 0;
  std::uint32_t write_bf16 = 0;
  std::uint32_t do_argmax = 1;
  std::uint32_t write_draft_tok = 1;
};

struct Dsv41MarkovHeadPartParamsHost {
  std::uint32_t vocab = 0;
  std::uint32_t rank = 0;
  std::uint32_t padded_k = 0;
  std::uint32_t groups_per_row = 0;
  std::uint32_t step_idx = 0;
  std::uint32_t rows_per_tg = 64U;
  std::uint32_t write_bf16 = 0;
  std::uint32_t do_argmax = 1;
};

struct Dsv41MarkovArgmaxReduceParamsHost {
  std::uint32_t num_tgs = 0;
  std::uint32_t step_idx = 0;
  std::uint32_t write_draft_tok = 1;
};

struct Dsv41VerifyRingCopyParamsHost {
  std::uint32_t hd = 0;
  std::uint32_t win_size = 0;
  std::uint32_t start_pos = 0;
  std::uint32_t idx_begin = 0;
  std::uint32_t idx_end = 0;
  std::uint32_t restore = 0;
  std::uint32_t backup_stride = 0;
};

struct Dsv41VerifyCompReconstructParamsHost {
  std::uint32_t hd = 0;
  std::uint32_t ratio = 0;
  std::uint32_t sp = 0;
  std::uint32_t new_pos = 0;
};

static_assert(offsetof(MivtDecodeGateUpParamsHost, expert_stride_u32) == 24,
              "MivtDecodeGateUpParamsHost layout mismatch");
static_assert(offsetof(MivtDecodeDownParamsHost, expert_stride_u32) == 24,
              "MivtDecodeDownParamsHost layout mismatch");
static_assert(offsetof(MivtVerifyGemmParamsHost, expert_stride_u32) == 24,
              "MivtVerifyGemmParamsHost layout mismatch");
static_assert(offsetof(MivtWxA8GemmParamsHost, expert_stride_u32) == 32,
              "MivtWxA8GemmParamsHost layout mismatch");
static_assert(offsetof(Dsv41MivtRowExactGateUpParamsHost, expert_stride_u32) == 24,
              "Dsv41MivtRowExactGateUpParamsHost layout mismatch");
static_assert(offsetof(Dsv41MivtRowExactDownParamsHost, expert_stride_u32) == 24,
              "Dsv41MivtRowExactDownParamsHost layout mismatch");

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

[[nodiscard]] std::uint32_t align_up(std::uint32_t v, std::uint32_t a) noexcept {
  return ((v + a - 1U) / a) * a;
}

[[nodiscard]] std::uint64_t align_up64(std::uint64_t v,
                                       std::uint64_t a) noexcept {
  return ((v + a - 1ULL) / a) * a;
}

struct PlaneRef {
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
  std::uint64_t bytes = 0;
};

struct MatWeightRef {
  std::string name;
  std::string format;
  std::string layout;
  std::string input_transform = "none";
  std::vector<std::uint64_t> shape;
  std::uint64_t rows = 0;
  std::uint64_t cols = 0;
  std::uint64_t padded_k = 0;
  PlaneRef p0;
  PlaneRef p1;
  PlaneRef p2;
  PlaneRef p3;

  [[nodiscard]] bool valid() const noexcept { return p0.buf != nil; }
  [[nodiscard]] bool is_q8() const noexcept {
    return format == "oq_affine_q8_g64_bf16_v1";
  }
  [[nodiscard]] bool is_mivfp4() const noexcept {
    return format == "mivfp4_gauss_g64_s16_v1";
  }
  [[nodiscard]] bool is_direct() const noexcept {
    return format == "direct_bf16_v1" || format == "direct_f32_v1" ||
           format == "direct_fp32_v1";
  }
  [[nodiscard]] bool is_f32() const noexcept {
    return format == "direct_f32_v1" || format == "direct_fp32_v1";
  }
  [[nodiscard]] MivtFormatId mivt_fmt() const {
    return parse_mivt_format_id(format);
  }
};

PlaneRef to_plane_ref(const MaterializedWeightView &wv,
                      std::string_view kind) {
  const MaterializedPlaneView *pv = nullptr;
  for (const auto &pl : wv.planes) {
    if (pl.kind == kind) {
      pv = &pl;
      break;
    }
  }
  if (pv == nullptr || pv->buffer == nullptr) {
    throw std::runtime_error("Missing plane '" + std::string(kind) + "' on " +
                             wv.name);
  }
  return PlaneRef{
      .buf = (__bridge id<MTLBuffer>)pv->buffer->native_mtl_buffer(),
      .offset = static_cast<NSUInteger>(pv->offset),
      .bytes = pv->bytes,
  };
}

MatWeightRef make_weight_ref(const MaterializedModel &mat,
                             std::string_view name) {
  const auto wv = mat.parent_view(name);
  MatWeightRef r;
  r.name = wv.name;
  r.format = wv.format;
  r.layout = wv.layout;
  r.input_transform = wv.input_transform;
  r.shape = wv.parent_shape;
  r.padded_k = wv.padded_k;
  if (wv.parent_shape.size() >= 2U) {
    r.rows = wv.parent_shape[wv.parent_shape.size() - 2U];
    r.cols = wv.parent_shape.back();
  } else if (wv.parent_shape.size() == 1U) {
    r.rows = wv.parent_shape[0];
    r.cols = 1;
  } else {
    r.rows = wv.row_count;
    r.cols = wv.in_features;
  }

  if (r.is_direct()) {
    r.p0 = to_plane_ref(wv, "data");
  } else if (r.is_q8()) {
    r.p0 = to_plane_ref(wv, "code");
    r.p1 = to_plane_ref(wv, "scale");
    r.p2 = to_plane_ref(wv, "bias");
  } else if (r.is_mivfp4()) {
    r.p0 = to_plane_ref(wv, "nax_codes");
    r.p1 = to_plane_ref(wv, "nax_ms");
  } else if (wv.format.starts_with("mivt_syav_")) {
    r.p0 = to_plane_ref(wv, "tq_words");
    r.p1 = to_plane_ref(wv, "tq_rscale");
    r.p2 = to_plane_ref(wv, "tq_isign");
    r.p3 = to_plane_ref(wv, "tq_osign");
  } else {
    throw std::runtime_error("Unsupported format '" + wv.format + "' for " +
                             wv.name);
  }
  return r;
}

std::optional<MatWeightRef> maybe_weight_ref(const MaterializedModel &mat,
                                             std::string_view name) {
  if (!mat.has_object(name)) {
    return std::nullopt;
  }
  return make_weight_ref(mat, name);
}

struct BlockRefs {
  MatWeightRef attn_norm;
  MatWeightRef ffn_norm;
  MatWeightRef hc_attn_fn;
  MatWeightRef hc_attn_scale;
  MatWeightRef hc_attn_base;
  MatWeightRef hc_ffn_fn;
  MatWeightRef hc_ffn_scale;
  MatWeightRef hc_ffn_base;

  MatWeightRef wq_a;
  MatWeightRef q_norm;
  MatWeightRef wq_b;
  MatWeightRef wkv;
  MatWeightRef kv_norm;
  MatWeightRef wo_a;
  MatWeightRef wo_b;
  MatWeightRef attn_sink;

  bool has_compressor = false;
  MatWeightRef comp_wkv;
  MatWeightRef comp_wgate;
  MatWeightRef comp_norm;

  bool has_indexer = false;
  bool has_indexer_k = false;
  MatWeightRef idx_wq_b;
  MatWeightRef idx_weights_proj;
  MatWeightRef idx_wk;
  MatWeightRef idx_k_norm;

  bool has_engram = false;
  MatWeightRef eng_wkv;
  MatWeightRef eng_q_w;
  MatWeightRef eng_k_w;

  MatWeightRef ffn_gate;
  MatWeightRef ffn_gate_bias;
  MatWeightRef ffn_gate_bias_vl;
  MatWeightRef shared_w1;
  MatWeightRef shared_w2;
  MatWeightRef shared_w3;
  MatWeightRef experts_w1;
  MatWeightRef experts_w2;
  MatWeightRef experts_w3;
  std::uint32_t w13_isign_stride_bytes = 0;
  std::uint32_t w2_isign_stride_bytes = 0;
};

void populate_block_refs(const MaterializedModel &mat, std::string_view prefix,
                         std::int32_t num_experts, bool is_kv_src,
                         bool is_idx_src, bool is_engram, BlockRefs &out) {
  (void)num_experts;
  const std::string p(prefix);
  out.attn_norm = make_weight_ref(mat, p + ".attn_norm.weight");
  out.ffn_norm = make_weight_ref(mat, p + ".ffn_norm.weight");
  out.hc_attn_fn = make_weight_ref(mat, p + ".hc_attn_fn");
  out.hc_attn_scale = make_weight_ref(mat, p + ".hc_attn_scale");
  out.hc_attn_base = make_weight_ref(mat, p + ".hc_attn_base");
  out.hc_ffn_fn = make_weight_ref(mat, p + ".hc_ffn_fn");
  out.hc_ffn_scale = make_weight_ref(mat, p + ".hc_ffn_scale");
  out.hc_ffn_base = make_weight_ref(mat, p + ".hc_ffn_base");

  out.wq_a = make_weight_ref(mat, p + ".attn.wq_a");
  out.q_norm = make_weight_ref(mat, p + ".attn.q_norm.weight");
  out.wq_b = make_weight_ref(mat, p + ".attn.wq_b");
  out.wkv = make_weight_ref(mat, p + ".attn.wkv");
  out.kv_norm = make_weight_ref(mat, p + ".attn.kv_norm.weight");
  out.wo_a = make_weight_ref(mat, p + ".attn.wo_a");
  out.wo_b = make_weight_ref(mat, p + ".attn.wo_b");
  out.attn_sink = make_weight_ref(mat, p + ".attn.attn_sink");

  if (is_kv_src && mat.has_object(p + ".attn.compressor.wkv")) {
    out.has_compressor = true;
    out.comp_wkv = make_weight_ref(mat, p + ".attn.compressor.wkv");
    if (mat.has_object(p + ".attn.compressor.wgate")) {
      out.comp_wgate = make_weight_ref(mat, p + ".attn.compressor.wgate");
    }
    out.comp_norm = make_weight_ref(mat, p + ".attn.compressor.norm.weight");
  }
  if (is_idx_src && mat.has_object(p + ".attn.indexer.wq_b")) {
    out.has_indexer = true;
    out.idx_wq_b = make_weight_ref(mat, p + ".attn.indexer.wq_b");
    out.idx_weights_proj = make_weight_ref(mat, p + ".attn.indexer.weights_proj");
    if (mat.has_object(p + ".attn.indexer.wk")) {
      out.has_indexer_k = true;
      out.idx_wk = make_weight_ref(mat, p + ".attn.indexer.wk");
      out.idx_k_norm = make_weight_ref(mat, p + ".attn.indexer.k_norm.weight");
    }
  }
  if (is_engram && mat.has_object(p + ".engram.wkv")) {
    out.has_engram = true;
    out.eng_wkv = make_weight_ref(mat, p + ".engram.wkv");
    out.eng_q_w = make_weight_ref(mat, p + ".engram.q_weight");
    out.eng_k_w = make_weight_ref(mat, p + ".engram.k_weight");
  }

  out.ffn_gate = make_weight_ref(mat, p + ".ffn.gate");
  out.ffn_gate_bias = make_weight_ref(mat, p + ".ffn.gate.bias");
  if (auto vl = maybe_weight_ref(mat, p + ".ffn.gate.bias_vl")) {
    out.ffn_gate_bias_vl = *vl;
  } else {
    out.ffn_gate_bias_vl = out.ffn_gate_bias;
  }
  out.shared_w1 = make_weight_ref(mat, p + ".ffn.shared_experts.w1");
  out.shared_w2 = make_weight_ref(mat, p + ".ffn.shared_experts.w2");
  out.shared_w3 = make_weight_ref(mat, p + ".ffn.shared_experts.w3");
  out.experts_w1 = make_weight_ref(mat, p + ".ffn.experts.w1");
  out.experts_w2 = make_weight_ref(mat, p + ".ffn.experts.w2");
  out.experts_w3 = make_weight_ref(mat, p + ".ffn.experts.w3");

  // MIVT2.5e encoders always write shared row-0 isign identically across experts (isign_stride_bytes = 0)
  out.w13_isign_stride_bytes = 0U;
  out.w2_isign_stride_bytes = 0U;
}

EngramHashTable load_engram_hash_table_json(const std::filesystem::path &path,
                                            const DeepSeekV41Config &cfg) {
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("Cannot open engram_hash_table.json: " +
                             path.string());
  }
  const Json doc = Json::parse(in);
  EngramHashTable ht;
  ht.compressed_vocab_size = doc.at("compressed_vocab_size").get<std::int64_t>();
  ht.pad_id = doc.at("pad_id").get<std::int64_t>();
  ht.n_hash_cols = doc.at("n_hash_cols").get<std::int32_t>();
  ht.token_map = doc.at("token_map").get<std::vector<std::int64_t>>();
  if (static_cast<std::int32_t>(ht.token_map.size()) < cfg.vocab_size) {
    ht.token_map.resize(static_cast<std::size_t>(cfg.vocab_size), ht.pad_id);
  }
  for (const auto &row : doc.at("multipliers")) {
    for (const auto &v : row) {
      ht.multipliers.push_back(v.get<std::int64_t>());
    }
  }
  for (const auto &row : doc.at("primes")) {
    for (const auto &v : row) {
      ht.primes.push_back(v.get<std::int64_t>());
    }
  }
  for (const auto &row : doc.at("offsets")) {
    for (const auto &v : row) {
      ht.offsets.push_back(v.get<std::int64_t>());
    }
  }
  return ht;
}

std::filesystem::path resolve_model_file(const LoadOptions &options,
                                         const std::filesystem::path &model_dir,
                                         const char *override_key,
                                         const char *default_name) {
  if (const auto it = options.path_overrides.find(override_key);
      it != options.path_overrides.end() && !it->second.empty()) {
    return std::filesystem::path(it->second);
  }
  return model_dir / default_name;
}

std::filesystem::path resolve_kernel_dir(const LoadOptions &options) {
  if (const auto it = options.path_overrides.find("kernel_directory");
      it != options.path_overrides.end() && !it->second.empty()) {
    return std::filesystem::path(it->second);
  }
  if (const char *env = std::getenv("OMLX_M5_KERNEL_DIR");
      env != nullptr && env[0] != '\0') {
    return std::filesystem::path(env);
  }
  throw std::runtime_error(
      "DeepSeekV41Backend requires path_overrides[\"kernel_directory\"] or OMLX_M5_KERNEL_DIR");
}

void compute_yarn_inv_freq(std::int32_t rope_dim, std::int32_t orig_len,
                           double theta, double factor, double beta_fast,
                           double beta_slow, std::vector<float> &out) {
  const std::int32_t half = rope_dim / 2;
  out.resize(static_cast<std::size_t>(half));
  for (std::int32_t i = 0; i < half; ++i) {
    out[static_cast<std::size_t>(i)] = static_cast<float>(
        1.0 / std::pow(theta, static_cast<double>(2 * i) /
                                  static_cast<double>(rope_dim)));
  }
  if (orig_len > 0) {
    auto corr_dim = [&](double rots) {
      return static_cast<double>(rope_dim) *
             std::log(static_cast<double>(orig_len) /
                      (rots * 2.0 * 3.14159265358979323846)) /
             (2.0 * std::log(theta));
    };
    const double low = std::max(std::floor(corr_dim(beta_fast)), 0.0);
    const double high =
        std::min(std::ceil(corr_dim(beta_slow)), static_cast<double>(rope_dim - 1));
    const double span = std::max(high - low, 1.0e-3);
    for (std::int32_t i = 0; i < half; ++i) {
      const double ramp =
          std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
      const double smooth = 1.0 - ramp;
      const double f = static_cast<double>(out[static_cast<std::size_t>(i)]);
      out[static_cast<std::size_t>(i)] =
          static_cast<float>((f / factor) * (1.0 - smooth) + f * smooth);
    }
  }
}

[[nodiscard]] id<MTLBuffer> new_shared_buf(id<MTLDevice> device,
                                           std::size_t bytes) {
  const NSUInteger len = static_cast<NSUInteger>(std::max<std::size_t>(256U, bytes));
  id<MTLBuffer> buf =
      [device newBufferWithLength:len options:MTLResourceStorageModeShared];
  if (buf == nil) {
    throw std::runtime_error("MTLBuffer allocation failed for " +
                             std::to_string(len) + " bytes");
  }
  std::memset([buf contents], 0, len);
  return buf;
}

[[nodiscard]] id<MTLBuffer> new_private_buf(id<MTLDevice> device,
                                            std::size_t bytes) {
  const NSUInteger len = static_cast<NSUInteger>(std::max<std::size_t>(256U, bytes));
  id<MTLBuffer> buf =
      [device newBufferWithLength:len options:MTLResourceStorageModePrivate];
  if (buf == nil) {
    throw std::runtime_error("Private MTLBuffer allocation failed for " +
                             std::to_string(len) + " bytes");
  }
  return buf;
}

struct SlotState {
  std::uint32_t slot_id = 0;
  std::int32_t cur_pos = 0;
  bool allocated = false;
  // Per-layer caches
  std::vector<id<MTLBuffer>> win_kv_cache;      // [L] float [win * hd]
  std::vector<id<MTLBuffer>> compress_kv_cache; // [L] (owners only)
  std::vector<id<MTLBuffer>> index_k_cache;     // [L] bfloat (owners only)
  std::vector<id<MTLBuffer>> comp_kv_state;     // [L] float [ratio * hd]
  std::vector<id<MTLBuffer>> comp_sc_state;     // [L] float [ratio * hd]
  std::vector<id<MTLBuffer>> mtp_win_kv_cache;  // [n_mtp] float [win * hd]
  std::int32_t mtp_kv_seeded_pos = -1;
  std::uint32_t decoder_win_valid_from = 0U;
  std::vector<std::int64_t> engram_token_cache; // [max_seq_len]
  // Exact committed token sequence present in this slot's KV caches (invariant: kv_tokens.size() == cur_pos).
  std::vector<std::int32_t> kv_tokens;
  std::vector<std::int32_t> prompt_and_gen_tokens;
  std::uint64_t allocated_bytes = 0;
  std::uint64_t session_hash = 0;
  std::uint64_t last_used_seq = 0;
  bool active = false;
};

struct ForwardOutputs {
  std::vector<float> logits;              // [logit_rows * vocab]
  std::vector<float> main_hidden;         // [out_rows * n_targets * hidden]
  std::vector<std::int32_t> argmax_tokens; // [logit_rows] when gpu_argmax_only
  double elapsed_ms = 0.0;
  double verify_unique_experts_avg = 0.0;
  std::uint64_t verify_read_bytes = 0ULL;
  std::uint64_t verify_routed_bytes = 0ULL;
};

} // namespace

// ---------------------------------------------------------------------------
// DeepSeekV41Backend::Impl
// ---------------------------------------------------------------------------

class DeepSeekV41Backend::Impl final {
public:
  LoadOptions options;
  std::filesystem::path model_dir;
  std::filesystem::path kernel_dir;
  MetalContext context;
  id<MTLDevice> device = nil;
  bool is_apple10 = false;
  id<MTLCommandQueue> queue = nil;
  std::optional<MetalResidencySet> residency;

  DeepSeekV41Config cfg;
  DeepSeekV41RuntimePolicy runtime_policy;
  SamplingContract sampling_contract = SamplingContract::LegacyRejectionV1;
  bool use_fp4_compress_kv = true;
  std::uint32_t compress_record_bytes = 0;
  float gate_temp_cfg = 1.0F;
  std::uint32_t max_context = 4096U;
  std::uint32_t max_concurrency = 1U;
  bool mtp_enabled_cfg = false;
  bool hetero_bm_enabled = true;
  MivtRuntimeFlags mivt_flags{};
  bool row_exact_mode = false;
  bool disable_fast_csa2 = false;
  bool disable_concurrent_batch = false;
  bool disable_fast_verify = false;
  bool disable_fused_hc = false;
  bool disable_fast_linear = false;
  bool disable_verify_via_decode = false;
  bool disable_smallm_nax = false;
  bool disable_dynamic_k = false;
  bool disable_wxa8_v2 = false;
  bool disable_wxa8_v3 = false;
  bool disable_indexer_v2 = false;
  bool disable_csa2_prefill_v2 = false;
  bool disable_nax_indexer = false;
  bool disable_nax_csa2 = false;
  bool disable_bucketize_split = false;
  bool disable_engram_overlap = false;
  bool disable_ced_prefill = false;
  bool disable_confidence_cut = false;
  bool disable_context_copy = false;
  bool disable_gemv_v5 = false;
  bool disable_moe_wave_overlap = false;
  bool disable_mega_hc = false;
  bool disable_mla_csa2_v5 = false;
  bool disable_early_cb_commit = false;
  bool disable_moe_decode_v5 = false;
  bool disable_batch_smallops = false;
  bool disable_batch_gpu_sample = false;
  bool disable_batch_gemv_v5 = false;
  bool disable_batch_moe_v5 = false;
  bool disable_batch_mtp = false;
  std::uint32_t batch_mtp_k_b2 = 3U;
  std::uint32_t batch_mtp_k_b4 = 1U;
  std::uint32_t batch_mtp_max_b = 4U;
  float dsv41_conf_threshold = 0.60F;
  std::uint32_t prefill_chunk_base = 2048U;
  std::shared_ptr<UmaMemoryArbiter> uma_arbiter;
  std::uint32_t uma_client_id = 0;
  bool uma_set_engram_reserve = false;
  std::unique_ptr<NvmeKvTier> nvme_tier;
  struct NvmeSlotRecord {
    std::uint64_t session_key = 0;
    std::vector<std::int32_t> tokens;
  };
  std::vector<NvmeSlotRecord> nvme_checkpoints;
  struct PrefixSnapshotEntry {
    std::uint64_t key = 0;
    std::vector<std::int32_t> tokens;
    std::vector<std::byte> blob;
    bool pinned = false;
    std::uint64_t last_use_seq = 0;
  };
  std::vector<PrefixSnapshotEntry> prefix_snapshots;
  std::uint64_t prefix_cache_budget_bytes = 2ULL << 30;
  std::uint64_t prefix_cache_used_bytes_val = 0ULL;
  std::uint64_t prefix_cache_pinned_bytes_val = 0ULL;
  std::uint64_t prefix_cache_clock = 0ULL;
  std::uint64_t slot_use_clock = 0ULL;
  std::mutex heavy_prefill_mu;

  std::optional<ArtifactModel> model_artifact;
  std::optional<MaterializedModel> model_mat;
  std::optional<ArtifactModel> mtp_artifact;
  std::optional<MaterializedModel> mtp_mat;
  std::vector<std::uint64_t> residency_kept_segments;
  std::vector<id<MTLBuffer>> retained_mtl_buffers;

  std::uint64_t main_weight_bytes = 0;
  std::uint64_t mtp_weight_bytes = 0;
  std::uint64_t engram_table_nvme_bytes = 0;
  std::uint64_t dense_backbone_bytes_per_step = 0;
  std::uint64_t lm_head_weight_bytes = 0;
  std::uint64_t avg_mla_proj_bytes_per_layer = 0;
  std::uint64_t avg_shared_bytes_per_layer = 0;
  std::uint64_t avg_hc_bytes_per_layer = 0;
  std::uint64_t avg_engram_proj_bytes_per_layer = 0;
  std::vector<std::uint64_t> routed_expert_bytes_per_layer;

  MatWeightRef embed_w;
  MatWeightRef head_w;
  MatWeightRef final_norm_w;
  std::vector<BlockRefs> layers;
  std::vector<std::int32_t> kv_owner_layer;
  std::vector<std::int32_t> index_owner_layer;
  std::vector<std::int32_t> engram_slot_of_layer;

  // DSpark MTP weights
  MatWeightRef mtp_main_proj;
  MatWeightRef mtp_main_norm;
  std::vector<BlockRefs> mtp_layers;
  MatWeightRef mtp_final_norm;
  MatWeightRef mtp_markov_embed;
  MatWeightRef mtp_markov_head;
  MatWeightRef mtp_conf_proj;

  // Engram SSD Offload & Hash Table
  bool has_engram = false;
  EngramHashTable hash_table;
  std::vector<std::shared_ptr<const DeepSeekEngramTable>> engram_tables;
  std::unique_ptr<DeepSeekEngramSharedEventBridge> engram_bridge;
  std::uint32_t engram_max_rows_per_step = 512U * 24U;
  std::uint64_t step_counter = 1ULL;
  struct PrefetchedEngramState {
    bool valid = false;
    SlotState *slot = nullptr;
    std::int32_t start_pos = 0;
    std::uint32_t seq_len = 0;
    std::uint64_t step_id = 0;
    std::vector<std::int32_t> tokens;
  };
  PrefetchedEngramState prefetched_engram;

  // Static RoPE inv_freq GPU buffers
  id<MTLBuffer> inv_freq_std_buf = nil;
  id<MTLBuffer> inv_freq_yarn_buf = nil;

  // Pipelines
  id<MTLComputePipelineState> pso_embed_q8 = nil;
  id<MTLComputePipelineState> pso_embed_direct = nil;
  id<MTLComputePipelineState> pso_q8_gather = nil;
  id<MTLComputePipelineState> pso_hc_mix_proj = nil;
  id<MTLComputePipelineState> pso_hc_mix_proj_splitk = nil;
  id<MTLComputePipelineState> pso_hc_mix_proj_splitk_smallm = nil;
  id<MTLComputePipelineState> pso_hc_mix_proj_v5_4out = nil;
  id<MTLComputePipelineState> pso_hc_mix_proj_prefill = nil;
  id<MTLComputePipelineState> pso_hc_split_sinkhorn = nil;
  id<MTLComputePipelineState> pso_hc_split_sinkhorn_splitk = nil;
  id<MTLComputePipelineState> pso_hc_split_sinkhorn_v5_sk8 = nil;
  id<MTLComputePipelineState> pso_hc_pre_rmsnorm = nil;
  id<MTLComputePipelineState> pso_hc_post = nil;
  id<MTLComputePipelineState> pso_hc_post_vec4 = nil;
  id<MTLComputePipelineState> pso_hc_post_collapse_rmsnorm = nil;
  id<MTLComputePipelineState> pso_hc_pcr_v5_p1 = nil;
  id<MTLComputePipelineState> pso_hc_pcr_v5_p2 = nil;
  id<MTLComputePipelineState> pso_rmsnorm = nil;
  id<MTLComputePipelineState> pso_rmsnorm_rope = nil;
  id<MTLComputePipelineState> pso_bf16_to_f32 = nil;
  id<MTLComputePipelineState> pso_f32_to_bf16 = nil;
  id<MTLComputePipelineState> pso_add_f32 = nil;
  id<MTLComputePipelineState> pso_fwht64 = nil;
  id<MTLComputePipelineState> pso_q8_gemv = nil;
  id<MTLComputePipelineState> pso_q8_gemv_v5_1row = nil;
  id<MTLComputePipelineState> pso_q8_gemv_v5_2row = nil;
  id<MTLComputePipelineState> pso_q8_v5_1row_m2 = nil;
  id<MTLComputePipelineState> pso_q8_v5_1row_m3 = nil;
  id<MTLComputePipelineState> pso_q8_v5_1row_m4 = nil;
  id<MTLComputePipelineState> pso_q8_v5_1row_m6 = nil;
  id<MTLComputePipelineState> pso_q8_v5_2row_m2 = nil;
  id<MTLComputePipelineState> pso_q8_v5_2row_m3 = nil;
  id<MTLComputePipelineState> pso_q8_v5_2row_m4 = nil;
  id<MTLComputePipelineState> pso_q8_v5_2row_m6 = nil;
  id<MTLComputePipelineState> pso_q8_v5_4row_m3 = nil;
  id<MTLComputePipelineState> pso_m4_v5_coal4_fwht_m2 = nil;
  id<MTLComputePipelineState> pso_m4_v5_coal8_fwht_m3 = nil;
  id<MTLComputePipelineState> pso_m4_v5_coal8_fwht_m4 = nil;
  id<MTLComputePipelineState> pso_m4_swiglu_v5_coal4_fwht_m2 = nil;
  id<MTLComputePipelineState> pso_q8_gemv_smallm = nil;
  id<MTLComputePipelineState> pso_q8_gemv_smallm_coal16 = nil;
  id<MTLComputePipelineState> pso_q8_nax_smallm = nil;
  id<MTLComputePipelineState> pso_q8_nax_m32_bn64 = nil;
  id<MTLComputePipelineState> pso_quant_a8 = nil;
  id<MTLComputePipelineState> pso_q8_gemm = nil;
  id<MTLComputePipelineState> pso_mivfp4_gemv = nil;
  id<MTLComputePipelineState> pso_mivfp4_gemv_coal16 = nil;
  id<MTLComputePipelineState> pso_mivfp4_gemv_v5_coal8_fwht = nil;
  id<MTLComputePipelineState> pso_mivfp4_gemv_v5_coal8_fwht_rope = nil;
  id<MTLComputePipelineState> pso_mivfp4_swiglu_v5_coal4_fwht = nil;
  id<MTLComputePipelineState> pso_direct_bf16_v5_1row = nil;
  id<MTLComputePipelineState> pso_mivfp4_gemv_smallm = nil;
  id<MTLComputePipelineState> pso_mivfp4_gemv_smallm_coal16 = nil;
  id<MTLComputePipelineState> pso_mivfp4_nax_smallm = nil;
  id<MTLComputePipelineState> pso_mivfp4_nax_smallm_bn64 = nil;
  id<MTLComputePipelineState> pso_mivfp4_swiglu_smallm = nil;
  id<MTLComputePipelineState> pso_mivfp4_swiglu_smallm_coal16 = nil;
  id<MTLComputePipelineState> pso_mivfp4_swiglu_nax_smallm = nil;
  id<MTLComputePipelineState> pso_splitk_reduce = nil;
  id<MTLComputePipelineState> pso_splitk_reduce_swiglu = nil;
  id<MTLComputePipelineState> pso_w4a8_mivfp4_bns16 = nil;
  id<MTLComputePipelineState> pso_w4a8_mivfp4_bns32 = nil;
  id<MTLComputePipelineState> pso_direct_linear = nil;
  id<MTLComputePipelineState> pso_direct_linear_prefill = nil;
  id<MTLComputePipelineState> pso_direct_linear_bf16_nax = nil;
  id<MTLComputePipelineState> pso_rope_pos = nil;
  id<MTLComputePipelineState> pso_rope_prefill = nil;
  id<MTLComputePipelineState> pso_fp4_act = nil;
  id<MTLComputePipelineState> pso_fp4_act_dual = nil;
  id<MTLComputePipelineState> pso_fp4_act_coal_bf16 = nil;
  id<MTLComputePipelineState> pso_win_kv_write = nil;
  id<MTLComputePipelineState> pso_comp_pool = nil;
  id<MTLComputePipelineState> pso_comp_pool_r2_par = nil;
  id<MTLComputePipelineState> pso_comp_pool_r2_tail = nil;
  id<MTLComputePipelineState> pso_comp_kv_store = nil;
  id<MTLComputePipelineState> pso_idx_k_store = nil;
  id<MTLComputePipelineState> pso_idx_score = nil;
  id<MTLComputePipelineState> pso_idx_score_nax_bt2 = nil;
  id<MTLComputePipelineState> pso_idx_score_nax_bf16_bt2 = nil;
  id<MTLComputePipelineState> pso_idx_score_nax_cand = nil;
  id<MTLComputePipelineState> pso_idx_score_nax_bf16_cand = nil;
  id<MTLComputePipelineState> pso_idx_cand = nil;
  id<MTLComputePipelineState> pso_idx_cand_r256 = nil;
  id<MTLComputePipelineState> pso_idx_cand_r2048 = nil;
  id<MTLComputePipelineState> pso_idx_apply_cand = nil;
  id<MTLComputePipelineState> pso_idx_topk = nil;
  id<MTLComputePipelineState> pso_idx_topk_r256 = nil;
  id<MTLComputePipelineState> pso_idx_topk_r2048 = nil;
  id<MTLComputePipelineState> pso_csa2_attn = nil;
  id<MTLComputePipelineState> pso_moe_gate = nil;
  id<MTLComputePipelineState> pso_moe_gate_v5 = nil;
  id<MTLComputePipelineState> pso_clamped_swiglu = nil;
  id<MTLComputePipelineState> pso_verify_bucket = nil;
  id<MTLComputePipelineState> pso_verify_bucket_split = nil;
  id<MTLComputePipelineState> pso_wxa8_bucket = nil;
  id<MTLComputePipelineState> pso_wxa8_bucket_v3 = nil;
  id<MTLComputePipelineState> pso_mivt_rmsnorm_rht64 = nil;
  id<MTLComputePipelineState> pso_mivt_rht64_a8 = nil;
  id<MTLComputePipelineState> pso_mivt_reduce_tokens = nil;
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_dec_gu_v3{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_dec_dn_v3{};
  id<MTLComputePipelineState> pso_mivt_dec_gu_v5_t3 = nil;
  id<MTLComputePipelineState> pso_mivt_dec_dn_v5_t3 = nil;
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver8_v4_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver8_v4_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver8_v5_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver8_v5_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver_r1_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver_r1_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver16_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_ver16_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_hot_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_hot_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_tail_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_tail_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v2_hot_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v2_hot_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v2_tail_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v2_tail_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v3_hot_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v3_hot_dn{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v3_tail_gu{};
  std::array<id<MTLComputePipelineState>, 3> pso_mivt_wxa8_v3_tail_dn{};
  id<MTLComputePipelineState> pso_engram_gate_inject = nil;
  id<MTLComputePipelineState> pso_dspark_tap_mean = nil;
  id<MTLComputePipelineState> pso_collapse_rms = nil;
  id<MTLComputePipelineState> pso_argmax = nil;
  id<MTLComputePipelineState> pso_copy_f32 = nil;
  id<MTLComputePipelineState> pso_mivfp4_swiglu_gemv = nil;
  id<MTLComputePipelineState> pso_mivfp4_swiglu_gemv_coal16 = nil;
  id<MTLComputePipelineState> pso_csa2_splitkv = nil;
  id<MTLComputePipelineState> pso_csa2_reduce = nil;
  id<MTLComputePipelineState> pso_csa2_reg_attn = nil;
  id<MTLComputePipelineState> pso_csa2_mqa_splitkv = nil;
  id<MTLComputePipelineState> pso_csa2_mqa_reduce = nil;
  id<MTLComputePipelineState> pso_csa2_mqa_reduce_v5_128t = nil;
  id<MTLComputePipelineState> pso_csa2_mqa_singlepass_v5 = nil;
  id<MTLComputePipelineState> pso_mtp_mqa_splitkv = nil;
  id<MTLComputePipelineState> pso_csa2_nax_prefill = nil;
  id<MTLComputePipelineState> pso_csa2_nax_prefill_k16 = nil;
  id<MTLComputePipelineState> pso_csa2_nax_prefill_v2_bf16 = nil;
  id<MTLComputePipelineState> pso_csa2_nax_prefill_v2_fp4 = nil;
  id<MTLComputePipelineState> pso_mivt_row_exact_gu = nil;
  id<MTLComputePipelineState> pso_mivt_row_exact_dn = nil;
  id<MTLComputePipelineState> pso_markov_gather = nil;
  id<MTLComputePipelineState> pso_markov_add_argmax = nil;
  id<MTLComputePipelineState> pso_markov_head_add_argmax_part = nil;
  id<MTLComputePipelineState> pso_markov_argmax_reduce = nil;
  id<MTLComputePipelineState> pso_verify_win_ring_copy = nil;
  id<MTLComputePipelineState> pso_verify_comp_reconstruct = nil;

  // GPU scratch buffers (resized lazily to >= needed capacity)
  std::uint32_t ws_max_rows = 0;
  std::uint64_t ws_max_idx_cells = 0;
  std::uint32_t ws_max_logit_rows = 0;
  id<MTLBuffer> ws_token_ids = nil;
  id<MTLBuffer> ws_pos_buf = nil;
  std::size_t pos_buf_cursor = 0;
  std::uint32_t batch_pos_offset_bytes = 0U;
  id<MTLBuffer> ws_row_indices = nil;
  id<MTLBuffer> ws_h_stream_buf[2] = {nil, nil};
  mutable int h_stream_idx = 0;
  [[nodiscard]] id<MTLBuffer> cur_h_stream() const noexcept {
    return ws_h_stream_buf[h_stream_idx & 1];
  }
  [[nodiscard]] id<MTLBuffer> next_h_stream() const noexcept {
    return ws_h_stream_buf[(h_stream_idx ^ 1) & 1];
  }
  id<MTLBuffer> ws_csa2_split_lse = nil;
  id<MTLBuffer> ws_csa2_split_acc = nil;
  id<MTLBuffer> ws_mtp_seed_tok = nil;
  id<MTLBuffer> ws_mtp_draft_toks = nil;
  id<MTLBuffer> ws_mtp_batch_x_norm = nil;
  std::vector<id<MTLBuffer>> ws_verify_win_bak;
  std::vector<id<MTLBuffer>> ws_verify_mtp_win_bak;
  std::vector<id<MTLBuffer>> ws_verify_comp_bak_kv;
  std::vector<id<MTLBuffer>> ws_verify_comp_bak_sc;
  id<MTLBuffer> ws_pre_mix = nil;
  id<MTLBuffer> ws_hc_mixes = nil;
  id<MTLBuffer> ws_hc_mix_part = nil;
  id<MTLBuffer> ws_hc_col_tmp = nil;
  id<MTLBuffer> ws_hc_part_ss = nil;
  id<MTLBuffer> ws_splitk_part = nil;
  id<MTLBuffer> ws_hc_post = nil;
  id<MTLBuffer> ws_hc_comb = nil;
  id<MTLBuffer> ws_x_in = nil;
  id<MTLBuffer> ws_x_norm = nil;
  id<MTLBuffer> ws_x_norm_bf16 = nil;
  id<MTLBuffer> ws_x_sub = nil;
  id<MTLBuffer> ws_qa = nil;
  id<MTLBuffer> ws_qr = nil;
  id<MTLBuffer> ws_q = nil;
  id<MTLBuffer> ws_kva = nil;
  id<MTLBuffer> ws_kv_chunk = nil;
  id<MTLBuffer> ws_wo_a_out = nil;
  id<MTLBuffer> ws_attn_out = nil;
  id<MTLBuffer> ws_c_kv = nil;
  id<MTLBuffer> ws_c_sc = nil;
  id<MTLBuffer> ws_latents = nil;
  id<MTLBuffer> ws_idx_k = nil;
  id<MTLBuffer> ws_idx_q = nil;
  id<MTLBuffer> ws_idx_q_f16 = nil;
  id<MTLBuffer> ws_idx_w = nil;
  id<MTLBuffer> ws_idx_scores = nil;
  std::uint64_t ws_idx_score_cells = 0ULL;
  std::uint64_t ws_cand_mask_cells = 0ULL;
  std::vector<id<MTLBuffer>> ws_shared_topk;
  std::vector<id<MTLBuffer>> ws_shared_cands;
  std::vector<id<MTLBuffer>> ws_shared_cand_ids;
  std::vector<id<MTLBuffer>> ws_shared_cand_cnt;
  std::vector<id<MTLBuffer>> ws_comp_verify_kv;
  std::vector<id<MTLBuffer>> ws_comp_verify_sc;
  id<MTLBuffer> ws_shared_out = nil;
  id<MTLBuffer> ws_comp_pool_tmp = nil;
  id<MTLBuffer> ws_gate_buf = nil;
  id<MTLBuffer> ws_up_buf = nil;
  id<MTLBuffer> ws_rot_buf = nil;
  id<MTLBuffer> ws_shared_rot_buf = nil;
  id<MTLBuffer> ws_a8_qa = nil;
  id<MTLBuffer> ws_a8_sa = nil;
  id<MTLBuffer> ws_a8_ra = nil;
  id<MTLBuffer> ws_tmp_bf16 = nil;
  id<MTLBuffer> ws_moe_logits = nil;
  id<MTLBuffer> ws_moe_topk_ids = nil;
  id<MTLBuffer> ws_moe_topk_w = nil;
  id<MTLBuffer> ws_moe_xsum = nil;
  id<MTLBuffer> ws_moe_mid_rot = nil;
  id<MTLBuffer> ws_moe_mid_xsum = nil;
  id<MTLBuffer> ws_moe_mid_qa = nil;
  id<MTLBuffer> ws_moe_mid_sa = nil;
  id<MTLBuffer> ws_moe_mid_ra = nil;
  id<MTLBuffer> ws_moe_hot_te = nil;
  id<MTLBuffer> ws_moe_hot_vr = nil;
  id<MTLBuffer> ws_moe_tail_te = nil;
  id<MTLBuffer> ws_moe_tail_vr = nil;
  id<MTLBuffer> ws_moe_tassign = nil;
  id<MTLBuffer> ws_moe_sorted_rw = nil;
  id<MTLBuffer> ws_moe_assign_pos = nil;
  id<MTLBuffer> ws_moe_exp_out = nil;
  id<MTLBuffer> ws_moe_ind_meta = nil;
  id<MTLBuffer> ws_eng_bf16 = nil;
  MetalBuffer ws_eng_bf16_mb;
  id<MTLBuffer> ws_eng_f32 = nil;
  id<MTLBuffer> ws_eng_kv = nil;
  id<MTLBuffer> ws_main_hidden = nil;
  id<MTLBuffer> ws_mtp_main_x = nil;
  id<MTLBuffer> ws_mtp_kv_cat = nil;
  id<MTLBuffer> ws_mtp_topk = nil;
  id<MTLBuffer> ws_mtp_markov_emb = nil;
  id<MTLBuffer> ws_mtp_markov_cur = nil;
  id<MTLBuffer> ws_mtp_markov_logits = nil;
  id<MTLBuffer> ws_mtp_conf_in = nil;
  id<MTLBuffer> ws_mtp_conf_out = nil;
  id<MTLBuffer> ws_logits_f32 = nil;
  id<MTLBuffer> ws_logits_bf16 = nil;
  id<MTLBuffer> ws_argmax_out = nil;
  id<MTLBuffer> ws_dummy_norm = nil;
  id<MTLBuffer> ws_dummy_opt = nil;
  MetalBuffer ws_logits_bf16_mb;
  std::unique_ptr<PositionKeyedSampler> pos_sampler;

  // Optional WP0 per-layer probe accumulator
  struct ProbeDumpState {
    bool active = false;
    std::uint32_t rows_in_chunk = 0;
    // Key -> GPU Shared buffer for current chunk (allocated lazily)
    struct Item {
      std::string dtype; // "f32" | "i32" | "i64"
      std::uint32_t cols = 0;
      std::size_t elem_size = 4;
      id<MTLBuffer> gpu_buf = nil;
      std::vector<std::byte> accum;
    };
    std::vector<std::string> order;
    std::unordered_map<std::string, Item> items;
    id<MTLBuffer> tmp_mean_buf = nil;
    std::uint32_t tmp_mean_rows = 0;

    void record_cpu(const std::string &name, const std::string &dtype,
                    std::uint32_t cols, const void *src,
                    std::size_t n_elems, std::size_t elem_size) {
      auto &it = items[name];
      if (it.cols == 0U) {
        it.dtype = dtype;
        it.cols = cols;
        it.elem_size = elem_size;
        order.push_back(name);
      }
      const auto *p = static_cast<const std::byte *>(src);
      it.accum.insert(it.accum.end(), p, p + n_elems * elem_size);
    }

    id<MTLBuffer> ensure_gpu(id<MTLDevice> dev, const std::string &name,
                             const std::string &dtype, std::uint32_t rows,
                             std::uint32_t cols, std::size_t elem_size) {
      auto &it = items[name];
      if (it.cols == 0U) {
        it.dtype = dtype;
        it.cols = cols;
        it.elem_size = elem_size;
        order.push_back(name);
      }
      const std::size_t need =
          std::max<std::size_t>(256U, static_cast<std::size_t>(rows) * cols * elem_size);
      if (it.gpu_buf == nil || [it.gpu_buf length] < need) {
        it.gpu_buf = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
      }
      return it.gpu_buf;
    }

    void flush_chunk_gpu(std::uint32_t rows) {
      for (const auto &name : order) {
        auto &it = items[name];
        if (it.gpu_buf == nil) continue;
        const std::size_t bytes =
            static_cast<std::size_t>(rows) * it.cols * it.elem_size;
        const auto *p = static_cast<const std::byte *>([it.gpu_buf contents]);
        it.accum.insert(it.accum.end(), p, p + bytes);
      }
    }
  };
  ProbeDumpState *probe_dump = nullptr;

  std::vector<SlotState> slots;
  std::mutex state_mu;
  std::thread::id owner_thread{};
  bool owner_bound = false;
  std::string fault_error;
  std::atomic<bool> stop_requested{false};
  std::atomic<std::uint64_t> active_requests{0};
  std::atomic<std::uint64_t> total_tokens_emitted{0};
  std::atomic<std::uint64_t> prefix_hits{0};
  std::atomic<std::uint64_t> prefix_partial_hits{0};
  std::atomic<std::uint64_t> prefix_misses{0};
  std::atomic<std::uint64_t> prefix_restored_tokens{0};
  std::atomic<std::uint64_t> spec_rounds_total{0};
  std::atomic<std::uint64_t> spec_proposal_tokens_total{0};
  std::atomic<std::uint64_t> spec_accepted_tokens_total{0};
  std::atomic<std::uint64_t> nvme_offloaded_bytes{0};
  std::atomic<std::uint64_t> nvme_restored_sessions{0};
  SchedulerHint scheduler_hint{};
  bool slot_batch_mode = true;
  bool profile_enabled = false;
  mutable bool capture_next_ar_buckets = false;
  mutable bool capture_next_verify_buckets = false;
  mutable bool capture_next_prefill_buckets = false;
  mutable bool capture_next_batched_buckets = false;

  static constexpr std::size_t kNumBuckets = 9U;

  struct BucketStats {
    std::uint32_t steps = 0;
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    double engram_io_ms = 0.0;
    double engram_l1_io_ms = 0.0;
    double engram_l14_io_ms = 0.0;
    std::uint64_t engram_rows = 0;
    double step0_wall_ms = 0.0;
    double step0_gpu_ms = 0.0;
    double step0_engram_io_ms = 0.0;
    double min_wall_ms = 1.0e30;
    double max_wall_ms = 0.0;
    // 0:mla_proj 1:indexer 2:csa2_attn 3:hc_rmsnorm 4:shared_expert 5:routed_moe 6:engram 7:lm_head 8:other
    std::array<double, kNumBuckets> buckets_ms{};
    bool buckets_captured = false;
    double buckets_wall_ms = 0.0;
    double buckets_gpu_ms = 0.0;
    double buckets_engram_io_ms = 0.0;
    double buckets_engram_l1_io_ms = 0.0;
    double buckets_engram_l14_io_ms = 0.0;
    std::uint64_t buckets_engram_rows = 0;
  };

  struct ProfileStats {
    BucketStats ar{};
    BucketStats ver{};
    BucketStats prefill{};
    BucketStats batched{};
    std::uint32_t batched_batch_size = 0;
    bool last_use_concurrent = false;
    bool last_slot_batch_mode = false;

    std::uint32_t mtp_draft_calls = 0;
    double mtp_draft_wall_ms = 0.0;
    double mtp_draft_3l_head_gpu_ms = 0.0;
    double mtp_draft_markov_gpu_ms = 0.0;
    std::array<std::uint32_t, 8> mtp_k_hist{};
    std::uint64_t cc_rounds = 0;
    std::uint64_t cc_proposed = 0;
    std::uint64_t cc_accepted = 0;

    std::uint32_t verify_save_calls = 0;
    double verify_save_ms = 0.0;
    std::uint32_t verify_restore_calls = 0;
    double verify_restore_ms = 0.0;

    void reset() { *this = ProfileStats{}; }
  };
  mutable ProfileStats prof{};

  static int bucket_index(const char *name) {
    if (std::strcmp(name, "mla_proj") == 0) return 0;
    if (std::strcmp(name, "indexer") == 0) return 1;
    if (std::strcmp(name, "csa2_attn") == 0) return 2;
    if (std::strcmp(name, "hc_rmsnorm") == 0) return 3;
    if (std::strcmp(name, "shared_expert") == 0) return 4;
    if (std::strcmp(name, "routed_moe") == 0) return 5;
    if (std::strcmp(name, "engram") == 0) return 6;
    if (std::strcmp(name, "lm_head") == 0) return 7;
    return 8; // other
  }

  static void record_bucket_stats(BucketStats &bs, bool captured,
                                  const std::array<double, kNumBuckets> &bms,
                                  double wall_ms, double gpu_ms,
                                  double eng_io_ms, double eng_l1_ms,
                                  double eng_l14_ms, std::uint64_t eng_rows) {
    if (captured) {
      bs.buckets_ms = bms;
      bs.buckets_captured = true;
      bs.buckets_wall_ms = wall_ms;
      bs.buckets_gpu_ms = gpu_ms;
      bs.buckets_engram_io_ms = eng_io_ms;
      bs.buckets_engram_l1_io_ms = eng_l1_ms;
      bs.buckets_engram_l14_io_ms = eng_l14_ms;
      bs.buckets_engram_rows = eng_rows;
    } else {
      if (bs.steps == 0U) {
        bs.step0_wall_ms = wall_ms;
        bs.step0_gpu_ms = gpu_ms;
        bs.step0_engram_io_ms = eng_io_ms;
      }
      bs.min_wall_ms = std::min(bs.min_wall_ms, wall_ms);
      bs.max_wall_ms = std::max(bs.max_wall_ms, wall_ms);
      ++bs.steps;
      bs.wall_ms += wall_ms;
      bs.gpu_ms += gpu_ms;
      bs.engram_io_ms += eng_io_ms;
      bs.engram_l1_io_ms += eng_l1_ms;
      bs.engram_l14_io_ms += eng_l14_ms;
      bs.engram_rows += eng_rows;
    }
  }

  std::string format_profile_json(const char *mode_str,
                                  const DeepSeekV41StepMetrics &m) const {
    const auto &p = prof;
    const auto avg_or_zero = [](double s, std::uint32_t n) {
      return n > 0U ? s / static_cast<double>(n) : 0.0;
    };
    auto buckets_json = [](const std::array<double, kNumBuckets> &b) {
      return Json{
          {"mla_proj", b[0]},
          {"indexer", b[1]},
          {"csa2_attn", b[2]},
          {"hc_rmsnorm", b[3]},
          {"shared_expert", b[4]},
          {"routed_moe", b[5]},
          {"engram", b[6]},
          {"lm_head", b[7]},
          {"other", b[8]},
      };
    };
    auto cat_json = [&](const BucketStats &bs) {
      return Json{
          {"steps", bs.steps},
          {"avg_wall_ms", avg_or_zero(bs.wall_ms, bs.steps)},
          {"avg_gpu_ms", avg_or_zero(bs.gpu_ms, bs.steps)},
          {"avg_engram_io_ms", avg_or_zero(bs.engram_io_ms, bs.steps)},
          {"avg_engram_l1_io_ms", avg_or_zero(bs.engram_l1_io_ms, bs.steps)},
          {"avg_engram_l14_io_ms", avg_or_zero(bs.engram_l14_io_ms, bs.steps)},
          {"avg_engram_rows", bs.steps > 0U
                                  ? static_cast<double>(bs.engram_rows) /
                                        static_cast<double>(bs.steps)
                                  : 0.0},
          {"step0_wall_ms", bs.step0_wall_ms},
          {"step0_gpu_ms", bs.step0_gpu_ms},
          {"step0_engram_io_ms", bs.step0_engram_io_ms},
          {"min_wall_ms", bs.steps > 0U ? bs.min_wall_ms : 0.0},
          {"max_wall_ms", bs.steps > 0U ? bs.max_wall_ms : 0.0},
          {"buckets_captured", bs.buckets_captured},
          {"buckets_wall_ms", bs.buckets_wall_ms},
          {"buckets_gpu_ms", bs.buckets_gpu_ms},
          {"buckets_engram_io_ms", bs.buckets_engram_io_ms},
          {"buckets_engram_l1_io_ms", bs.buckets_engram_l1_io_ms},
          {"buckets_engram_l14_io_ms", bs.buckets_engram_l14_io_ms},
          {"buckets_engram_rows", bs.buckets_engram_rows},
          {"buckets_ms", buckets_json(bs.buckets_ms)},
      };
    };
    const Json rep = {
        {"mode", mode_str},
        {"decode_ms", m.decode_ms},
        {"prefill_ms", m.prefill_ms},
        {"tokens_emitted", m.tokens_emitted},
        {"use_concurrent", p.last_use_concurrent},
        {"slot_batch_mode", p.last_slot_batch_mode},
        {"batched_batch_size", p.batched_batch_size},
        {"ar", cat_json(p.ar)},
        {"ver", cat_json(p.ver)},
        {"prefill", cat_json(p.prefill)},
        {"batched", cat_json(p.batched)},
        {"ar_steps", p.ar.steps},
        {"ar_avg_wall_ms", avg_or_zero(p.ar.wall_ms, p.ar.steps)},
        {"ar_avg_gpu_ms", avg_or_zero(p.ar.gpu_ms, p.ar.steps)},
        {"ar_buckets_ms", buckets_json(p.ar.buckets_ms)},
        {"ver_steps", p.ver.steps},
        {"ver_avg_wall_ms", avg_or_zero(p.ver.wall_ms, p.ver.steps)},
        {"ver_avg_gpu_ms", avg_or_zero(p.ver.gpu_ms, p.ver.steps)},
        {"ver_buckets_ms", buckets_json(p.ver.buckets_ms)},
        {"prefill_buckets_ms", buckets_json(p.prefill.buckets_ms)},
        {"batched_buckets_ms", buckets_json(p.batched.buckets_ms)},
        {"mtp_draft_calls", p.mtp_draft_calls},
        {"mtp_draft_avg_wall_ms", avg_or_zero(p.mtp_draft_wall_ms, p.mtp_draft_calls)},
        {"mtp_draft_avg_3l_head_gpu_ms",
         avg_or_zero(p.mtp_draft_3l_head_gpu_ms, p.mtp_draft_calls)},
        {"mtp_draft_avg_markov_gpu_ms",
         avg_or_zero(p.mtp_draft_markov_gpu_ms, p.mtp_draft_calls)},
        {"mtp_k_hist",
         {{"k1", p.mtp_k_hist[1]},
          {"k2", p.mtp_k_hist[2]},
          {"k3", p.mtp_k_hist[3]},
          {"k4", p.mtp_k_hist[4]},
          {"k5", p.mtp_k_hist[5]},
          {"k6", p.mtp_k_hist[6]},
          {"k7", p.mtp_k_hist[7]},
          {"other", p.mtp_k_hist[0]}}},
        {"context_copy_rounds", p.cc_rounds},
        {"context_copy_proposed", p.cc_proposed},
        {"context_copy_accepted", p.cc_accepted},
        {"verify_save_calls", p.verify_save_calls},
        {"verify_save_avg_ms", avg_or_zero(p.verify_save_ms, p.verify_save_calls)},
        {"verify_restore_calls", p.verify_restore_calls},
        {"verify_restore_avg_ms",
         avg_or_zero(p.verify_restore_ms, p.verify_restore_calls)},
    };
    return rep.dump();
  }

  static double cb_gpu_ms(id<MTLCommandBuffer> cbuf) {
    if (cbuf == nil) return 0.0;
    const double s = [cbuf GPUStartTime];
    const double e = [cbuf GPUEndTime];
    return (e > s && s > 0.0) ? (e - s) * 1000.0 : 0.0;
  }

  struct ComputeStream {
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id<MTLCommandQueue> queue = nil;
    bool bucket_capture = false;
    bool concurrent = false;
    bool has_dispatched = false;
    int cur_bucket = 8;
    std::vector<std::pair<int, id<MTLCommandBuffer>>> recorded_cbs{};

    id<MTLComputeCommandEncoder> next_compute(bool need_barrier = true,
                                              bool force_serial_barrier = false) {
      if (enc == nil) {
        enc = [cb computeCommandEncoderWithDispatchType:
                      (concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial)];
        has_dispatched = false;
      } else if ((concurrent && need_barrier && has_dispatched) ||
                 (!concurrent && force_serial_barrier)) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
      has_dispatched = true;
      return enc;
    }
    void end_compute() {
      if (enc != nil) {
        [enc endEncoding];
        enc = nil;
      }
      has_dispatched = false;
    }
    void switch_bucket(const char *name) {
      if (!bucket_capture || queue == nil) return;
      const int next_b = bucket_index(name);
      if (next_b == cur_bucket) return;
      end_compute();
      if (cb != nil) {
        recorded_cbs.emplace_back(cur_bucket, cb);
        [cb commit];
      }
      cb = [queue commandBuffer];
      cur_bucket = next_b;
    }
  };

  ~Impl() {
    drain_and_clear_engram_prefetch();
    if (uma_arbiter != nullptr) {
      if (uma_set_engram_reserve) {
        uma_arbiter->set_engram_page_cache_reserve_bytes(0ULL);
      }
      if (uma_client_id != 0U) {
        uma_arbiter->unregister_client(uma_client_id);
      }
    }
    if (nvme_tier != nullptr) {
      nvme_tier->shutdown();
      nvme_tier.reset();
    }
  }

  explicit Impl(const LoadOptions &opts)
      : options(opts), model_dir(opts.model_dir),
        kernel_dir(resolve_kernel_dir(opts)),
        context(MetalContext::create()) {
    device = (__bridge id<MTLDevice>)context.native_mtl_device();
    queue = (__bridge id<MTLCommandQueue>)context.native_mtl_command_queue();
    if (device == nil || queue == nil) {
      throw std::runtime_error("MTLDevice / MTLCommandQueue unavailable");
    }
    is_apple10 = ([device supportsFamily:MTLGPUFamilyApple10] == YES);

    const auto cfg_path = resolve_model_file(opts, model_dir, "config", "config.json");
    const auto qcfg = load_qwen_model_config(cfg_path);
    if (!qcfg.is_deepseek_v41) {
      throw std::invalid_argument("DeepSeekV41Backend requires model_type=deepseek_v41");
    }
    max_concurrency = static_cast<std::uint32_t>(std::max(1, opts.max_concurrency));
    max_context = static_cast<std::uint32_t>(std::max(64, opts.max_context));
    cfg = DeepSeekV41Config::from_qwen_config(
        qcfg, static_cast<std::int32_t>(max_concurrency),
        static_cast<std::int32_t>(max_context));
    sampling_contract = parse_sampling_contract(opts.sampling_contract);

    // Optional gate_temp override in config.json
    if (std::filesystem::is_regular_file(cfg_path)) {
      std::ifstream cin(cfg_path);
      const auto jdoc = Json::parse(cin, nullptr, false);
      if (jdoc.is_object()) {
        const Json &tc = jdoc.contains("text_config") ? jdoc["text_config"] : jdoc;
        if (tc.contains("gate_temp") && tc["gate_temp"].is_number()) {
          gate_temp_cfg = tc["gate_temp"].get<float>();
        }
      }
    }
    cfg.gate_temp = gate_temp_cfg;

    runtime_policy = DeepSeekV41RuntimePolicy::resolve(
        qcfg, 0ULL, opts.kv_dtype, opts.ple_residency, max_concurrency,
        max_context, opts.kv_accel_mode);

    // Honor explicit kv_dtype and runtime policy (WP1 fix: no unconditional OR)
    use_fp4_compress_kv = (opts.kv_dtype != "bf16");
    if (const auto it = opts.path_overrides.find("dsv41_compress_kv_mode");
        it != opts.path_overrides.end()) {
      use_fp4_compress_kv = (it->second != "bf16");
    }
    compress_record_bytes =
        use_fp4_compress_kv
            ? static_cast<std::uint32_t>(cfg.head_dim / 2 + cfg.head_dim / 16)
            : static_cast<std::uint32_t>(cfg.head_dim * 2);

    mivt_flags = MivtRuntimeFlags::from_env();
    hetero_bm_enabled = !mivt_flags.disable_hetero_bm;
    if (const char *penv = std::getenv("OMLX_M5_DSV41_PROFILE");
        penv != nullptr && std::strcmp(penv, "1") == 0) {
      profile_enabled = true;
    }
    if (const char *ptenv = std::getenv("OMLX_M5_PHASE_TIMING");
        ptenv != nullptr && std::strcmp(ptenv, "1") == 0) {
      profile_enabled = true;
    }
    if (opts.path_overrides.contains("profile")) {
      profile_enabled = true;
    }
    if (const auto it = opts.path_overrides.find("numeric_policy");
        it != opts.path_overrides.end() && it->second == "row_exact_portable_v1") {
      row_exact_mode = true;
    }
    if (const char *env = std::getenv("OMLX_M5_DSV41_ROW_EXACT");
        env != nullptr && env[0] != '\0' && std::string_view(env) != "0") {
      row_exact_mode = true;
    }
    if (const char *env = std::getenv("OMLX_M5_NUMERIC_POLICY");
        env != nullptr && std::string_view(env) == "row_exact_portable_v1") {
      row_exact_mode = true;
    }
    auto env_on = [](const char *name) {
      const char *v = std::getenv(name);
      return v != nullptr && v[0] != '\0' && std::string_view(v) != "0";
    };
    disable_fast_csa2 = env_on("OMLX_M5_DISABLE_DSV41_FAST_CSA2");
    disable_concurrent_batch = env_on("OMLX_M5_DISABLE_DSV41_CONCURRENT_BATCH");
    disable_fast_verify = env_on("OMLX_M5_DISABLE_DSV41_FAST_VERIFY");
    disable_fused_hc = env_on("OMLX_M5_DISABLE_DSV41_FUSED_HC");
    disable_fast_linear = env_on("OMLX_M5_DISABLE_DSV41_FAST_LINEAR");
    disable_verify_via_decode = env_on("OMLX_M5_DISABLE_DSV41_VERIFY_VIA_DECODE");
    disable_smallm_nax = env_on("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
    disable_dynamic_k = env_on("OMLX_M5_DISABLE_DSV41_DYNAMIC_K");
    disable_wxa8_v2 = env_on("OMLX_M5_DISABLE_DSV41_WXA8_V2");
    disable_wxa8_v3 = env_on("OMLX_M5_DISABLE_DSV41_WXA8_V3");
    disable_indexer_v2 = env_on("OMLX_M5_DISABLE_DSV41_INDEXER_V2");
    disable_csa2_prefill_v2 = env_on("OMLX_M5_DISABLE_DSV41_CSA2_PREFILL_V2");
    disable_nax_indexer = env_on("OMLX_M5_DISABLE_DSV41_NAX_INDEXER");
    disable_nax_csa2 = env_on("OMLX_M5_DISABLE_DSV41_NAX_CSA2");
    disable_bucketize_split = env_on("OMLX_M5_DISABLE_DSV41_BUCKETIZE_SPLIT");
    disable_engram_overlap = env_on("OMLX_M5_DISABLE_DSV41_ENGRAM_OVERLAP");
    disable_ced_prefill = env_on("OMLX_M5_DISABLE_DSV41_CED_PREFILL");
    disable_confidence_cut = env_on("OMLX_M5_DISABLE_DSV41_CONFIDENCE_CUT");
    disable_context_copy = env_on("OMLX_M5_DISABLE_DSV41_CONTEXT_COPY");
    disable_gemv_v5 = env_on("OMLX_M5_DISABLE_DSV41_GEMV_V5");
    disable_moe_wave_overlap = env_on("OMLX_M5_DISABLE_DSV41_MOE_WAVE_OVERLAP");
    disable_mega_hc = env_on("OMLX_M5_DISABLE_DSV41_MEGA_HC");
    disable_mla_csa2_v5 = env_on("OMLX_M5_DISABLE_DSV41_MLA_CSA2_V5");
    disable_early_cb_commit = env_on("OMLX_M5_DISABLE_DSV41_EARLY_CB_COMMIT");
    disable_moe_decode_v5 = env_on("OMLX_M5_DISABLE_DSV41_MOE_DECODE_V5");
    disable_batch_smallops = env_on("OMLX_M5_DISABLE_DSV41_BATCH_SMALLOPS");
    disable_batch_gpu_sample = env_on("OMLX_M5_DISABLE_DSV41_BATCH_GPU_SAMPLE");
    disable_batch_gemv_v5 = env_on("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5");
    disable_batch_moe_v5 = env_on("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5");
    disable_batch_mtp = env_on("OMLX_M5_DISABLE_DSV41_BATCH_MTP");
    if (const char *cenv = std::getenv("OMLX_M5_DSV41_CONF_CUT");
        cenv != nullptr && cenv[0] != '\0') {
      char *endp = nullptr;
      const float val = std::strtof(cenv, &endp);
      if (endp != cenv && std::isfinite(val) && val > 0.0F && val < 1.0F) {
        dsv41_conf_threshold = val;
      }
    }
    prefill_chunk_base = (max_context >= 8192U) ? 4096U : 2048U;
    if (const char *cenv = std::getenv("OMLX_M5_DSV41_PREFILL_CHUNK");
        cenv != nullptr && cenv[0] != '\0') {
      char *endp = nullptr;
      const unsigned long val = std::strtoul(cenv, &endp, 10);
      if (endp != cenv && val > 0UL) {
        std::uint32_t clamped =
            static_cast<std::uint32_t>(std::clamp(val, 64UL, 4096UL));
        clamped = (clamped / 64U) * 64U;
        if (clamped >= 64U) {
          prefill_chunk_base = clamped;
        }
      }
    }

    slot_batch_mode = (max_concurrency >= 2U);
    if (const auto it = opts.path_overrides.find("batch_mode");
        it != opts.path_overrides.end()) {
      slot_batch_mode = (it->second == "on");
    }

    const auto main_path =
        resolve_model_file(opts, model_dir, "artifact", "model.miv");
    if (!std::filesystem::is_regular_file(main_path)) {
      throw std::runtime_error("Missing DeepSeek-V4.1 model artifact: " +
                               main_path.string());
    }

    const bool disable_mtp =
        (opts.speculative.backend == SpeculativeBackend::none) ||
        (opts.path_overrides.contains("mtp") &&
         opts.path_overrides.at("mtp") == "off");
    const auto mtp_path =
        resolve_model_file(opts, model_dir, "mtp_artifact", "mtp.miv");
    const bool has_mtp_file =
        !disable_mtp && cfg.num_nextn_predict_layers > 0 &&
        std::filesystem::is_regular_file(mtp_path);

    const auto engram_path =
        resolve_model_file(opts, model_dir, "engram_artifact", "engram.miv");
    const bool has_engram_file =
        !cfg.engram_layer_ids.empty() &&
        std::filesystem::is_regular_file(engram_path);

    if (opts.progress_callback) {
      opts.progress_callback(LoadProgress{
          .phase = "preparing", .bytes_done = 0, .bytes_total = 0, .progress = 0.05});
    }

    // Open & plan materialization
    const bool verify_payload = !opts.path_overrides.contains("skip_verify_payload");
    model_artifact.emplace(ArtifactModel::open(main_path, verify_payload));

    MaterializationOptions mat_opts;
    mat_opts.components = {ModelComponent::text};
    mat_opts.expert_slice_threshold_bytes = 1920ULL << 20; // Keep 384xT3 in 1 slice
    mat_opts.require_verified_payload = verify_payload;
    mat_opts.memory_budget_bytes = opts.memory_budget_bytes;
    mat_opts.max_concurrency = max_concurrency;
    mat_opts.max_context = max_context;
    auto main_plan = plan_model_materialization(*model_artifact, context, mat_opts);
    main_weight_bytes = main_plan.resident_bytes;

    std::optional<ModelMaterializationPlan> mtp_plan;
    if (has_mtp_file) {
      mtp_artifact.emplace(ArtifactModel::open(mtp_path, verify_payload));
      MaterializationOptions mtp_mat_opts;
      mtp_mat_opts.components = {ModelComponent::mtp};
      mtp_mat_opts.expert_slice_threshold_bytes = 1920ULL << 20;
      mtp_mat_opts.require_verified_payload = verify_payload;
      mtp_plan.emplace(
          plan_model_materialization(*mtp_artifact, context, mtp_mat_opts));
      mtp_weight_bytes = mtp_plan->resident_bytes;
    }

    const std::uint64_t est_total_bytes = main_weight_bytes + mtp_weight_bytes;
    if (est_total_bytes >= (64ULL << 30)) {
      HostLoadPreflightRequest pf_req;
      pf_req.required_metal_bytes = est_total_bytes + (6ULL << 30);
      pf_req.engram_page_cache_reserve_bytes = 2ULL << 30;
      pf_req.recommended_wired_limit_bytes = 246ULL << 30;
      pf_req.is_deepseek_v41 = true;
      pf_req.own_already_allocated_bytes = context.current_allocated_bytes();
      const auto pf = run_host_load_preflight(pf_req);
      if (!pf.ok) {
        throw std::runtime_error(
            "DeepSeek-V4.1 M5 Ultra host memory preflight failed: " +
            pf.summary);
      }
    }

    if (opts.progress_callback) {
      opts.progress_callback(LoadProgress{
          .phase = "uploading", .bytes_done = 0, .bytes_total = est_total_bytes, .progress = 0.15});
    }
    model_mat.emplace(materialize_model(
        *model_artifact, std::move(main_plan), context,
        [&](std::uint64_t done, std::uint64_t tot) {
          if (opts.progress_callback && tot > 0ULL) {
            const double frac =
                0.15 + 0.65 * (static_cast<double>(done) / static_cast<double>(tot));
            opts.progress_callback(LoadProgress{
                .phase = "uploading", .bytes_done = done, .bytes_total = tot, .progress = frac});
          }
        }));

    if (mtp_plan.has_value()) {
      if (opts.progress_callback) {
        opts.progress_callback(LoadProgress{
            .phase = "draft_uploading", .bytes_done = 0, .bytes_total = mtp_weight_bytes, .progress = 0.82});
      }
      mtp_mat.emplace(
          materialize_model(*mtp_artifact, std::move(*mtp_plan), context));
      mtp_enabled_cfg = true;
    }

    residency = context.make_residency_set("dsv41.weights");
    for (std::uint64_t s = 0; s < model_mat->segment_count(); ++s) {
      context.residency_add_buffer(
          *residency, model_mat->segment(static_cast<std::uint32_t>(s)));
    }
    if (mtp_mat.has_value()) {
      for (std::uint64_t s = 0; s < mtp_mat->segment_count(); ++s) {
        context.residency_add_buffer(
            *residency, mtp_mat->segment(static_cast<std::uint32_t>(s)));
      }
    }
    context.residency_commit(*residency);

    resolve_weights();
    setup_engram(has_engram_file, engram_path);
    compile_pipelines();
    setup_rope_buffers();
    const std::uint32_t init_c = std::min<std::uint32_t>(
        static_cast<std::uint32_t>(max_context), 32768U + 256U);
    const std::uint32_t init_lrows = std::max<std::uint32_t>(
        {static_cast<std::uint32_t>(max_concurrency),
         static_cast<std::uint32_t>(std::max(1, cfg.dspark_block_size) + 1),
         16U});
    allocate_workspace(prefill_chunk_base, init_c, init_lrows);
    allocate_slots();

    {
      const std::uint64_t default_cap =
          (est_total_bytes >= (1ULL << 30)) ? (2ULL << 30) : (64ULL << 20);
      const std::uint64_t hard_cap =
          (est_total_bytes >= (1ULL << 30)) ? (4ULL << 30) : (128ULL << 20);
      prefix_cache_budget_bytes = default_cap;
      if (const auto it = opts.path_overrides.find("prefix_cache_bytes");
          it != opts.path_overrides.end() && !it->second.empty()) {
        char *endp = nullptr;
        const unsigned long long v = std::strtoull(it->second.c_str(), &endp, 10);
        if (endp != it->second.c_str() && v > 0ULL) {
          prefix_cache_budget_bytes = std::min<std::uint64_t>(v, hard_cap);
        }
      }
    }

    const bool enable_nvme =
        (opts.kv_accel_mode == KvAccelMode::kvmem ||
         opts.kv_accel_mode == KvAccelMode::kvmem_actkv ||
         !opts.kvmem_disk_path.empty() || !opts.kvmem_volumes.empty());
    if (enable_nvme) {
      NvmeKvTierConfig nc{};
      nc.disk_path = opts.kvmem_disk_path;
      nc.disk_gb = opts.kvmem_disk_gb > 0.0 ? opts.kvmem_disk_gb : 32.0;
      for (const auto &v : opts.kvmem_volumes) {
        NvmeVolumeConfig vc{};
        vc.disk_path = v.disk_path;
        vc.disk_gb = v.disk_gb;
        vc.priority = v.priority;
        vc.enabled = v.enabled;
        nc.volumes.push_back(std::move(vc));
      }
      nc.persist_on_shutdown = opts.prefix_cache_persist_on_shutdown;
      nc.startup_cold_ttl_seconds = opts.kv_cold_ttl_seconds;
      nc.startup_cold_ttl_include_pinned = opts.kv_cold_ttl_include_pinned;
      nc.model_digest =
          "dsv41_" + std::to_string(cfg.num_hidden_layers) + "l_h" +
          std::to_string(cfg.hidden_size) + "_" +
          (use_fp4_compress_kv ? "fp4" : "bf16");
      nvme_tier = std::make_unique<NvmeKvTier>(std::move(nc));
      if (!nvme_tier->ready()) {
        nvme_tier.reset();
      }
    }

    if (opts.uma_arbiter != nullptr) {
      uma_arbiter = opts.uma_arbiter;
      UmaMemoryClientCallbacks cb_mem{};
      cb_mem.pinned_bytes = [this]() -> std::uint64_t {
        return main_weight_bytes + mtp_weight_bytes + total_workspace_bytes();
      };
      cb_mem.warm_bytes = [this]() -> std::uint64_t {
        return total_kv_bytes() + prefix_cache_warm_bytes();
      };
      cb_mem.reclaim_warm_bytes = [this](std::uint64_t target_bytes,
                                         bool /*async_allowed*/) -> std::uint64_t {
        return trim_cache_internal(target_bytes).freed_bytes;
      };
      uma_client_id =
          uma_arbiter->register_client("deepseek_v41_backend", std::move(cb_mem));
      const std::uint64_t reserve =
          has_engram
              ? ((est_total_bytes >= (64ULL << 30) ||
                  opts.path_overrides.contains("force_engram_reserve_16g"))
                     ? (16ULL << 30)
                     : runtime_policy.engram_page_cache_reserve_bytes)
              : 0ULL;
      if (reserve > 0ULL) {
        uma_arbiter->set_engram_page_cache_reserve_bytes(reserve);
        uma_set_engram_reserve = true;
      }
    }

    if (opts.progress_callback) {
      opts.progress_callback(LoadProgress{
          .phase = "ready", .bytes_done = est_total_bytes, .bytes_total = est_total_bytes, .progress = 1.0});
    }
  }

  void resolve_weights() {
    embed_w = make_weight_ref(*model_mat, "embed");
    head_w = make_weight_ref(*model_mat, "head");
    final_norm_w = make_weight_ref(*model_mat, "norm.weight");

    const std::int32_t L = cfg.num_hidden_layers;
    layers.resize(static_cast<std::size_t>(L));
    kv_owner_layer.assign(static_cast<std::size_t>(L), -1);
    index_owner_layer.assign(static_cast<std::size_t>(L), -1);
    engram_slot_of_layer.assign(static_cast<std::size_t>(L), -1);

    for (std::size_t i = 0; i < cfg.engram_layer_ids.size(); ++i) {
      const auto el = cfg.engram_layer_ids[i];
      if (el >= 0 && el < L) {
        engram_slot_of_layer[static_cast<std::size_t>(el)] =
            static_cast<std::int32_t>(i);
      }
    }

    std::int32_t cur_kv = -1;
    std::int32_t cur_idx = -1;
    for (std::int32_t l = 0; l < L; ++l) {
      const bool is_kv_src =
          std::find(cfg.kv_source_layer_ids.begin(),
                    cfg.kv_source_layer_ids.end(), l) !=
          cfg.kv_source_layer_ids.end();
      const bool is_idx_src =
          std::find(cfg.index_source_layer_ids.begin(),
                    cfg.index_source_layer_ids.end(), l) !=
          cfg.index_source_layer_ids.end();
      if (is_kv_src) cur_kv = l;
      if (is_idx_src) cur_idx = l;
      const std::int32_t ratio =
          (l < static_cast<std::int32_t>(cfg.compress_ratios.size()))
              ? cfg.compress_ratios[static_cast<std::size_t>(l)]
              : 0;
      kv_owner_layer[static_cast<std::size_t>(l)] = (ratio > 0) ? cur_kv : -1;
      index_owner_layer[static_cast<std::size_t>(l)] = (ratio > 0) ? cur_idx : -1;

      const bool is_eng = engram_slot_of_layer[static_cast<std::size_t>(l)] >= 0;
      populate_block_refs(*model_mat, "layers." + std::to_string(l),
                          cfg.n_routed_experts, is_kv_src, is_idx_src, is_eng,
                          layers[static_cast<std::size_t>(l)]);
    }

    if (mtp_mat.has_value() && cfg.num_nextn_predict_layers > 0) {
      const std::int32_t n_mtp = cfg.num_nextn_predict_layers;
      mtp_layers.resize(static_cast<std::size_t>(n_mtp));
      mtp_main_proj = make_weight_ref(*mtp_mat, "mtp.0.main_proj");
      mtp_main_norm = make_weight_ref(*mtp_mat, "mtp.0.main_norm.weight");
      const std::int32_t dspark_exp =
          cfg.dspark_n_routed_experts > 0 ? cfg.dspark_n_routed_experts
                                          : cfg.n_routed_experts;
      for (std::int32_t m = 0; m < n_mtp; ++m) {
        populate_block_refs(*mtp_mat, "mtp." + std::to_string(m), dspark_exp,
                            false, false, false,
                            mtp_layers[static_cast<std::size_t>(m)]);
      }
      const std::string last_p = "mtp." + std::to_string(n_mtp - 1);
      mtp_final_norm = make_weight_ref(*mtp_mat, last_p + ".norm.weight");
      mtp_markov_embed = make_weight_ref(*mtp_mat, last_p + ".markov_head.embed");
      mtp_markov_head = make_weight_ref(*mtp_mat, last_p + ".markov_head.head");
      mtp_conf_proj =
          make_weight_ref(*mtp_mat, last_p + ".confidence_head.proj.weight");
    }

    auto wt_bytes = [](const MatWeightRef &w) -> std::uint64_t {
      return w.p0.bytes + w.p1.bytes + w.p2.bytes + w.p3.bytes;
    };
    lm_head_weight_bytes = wt_bytes(head_w);
    dense_backbone_bytes_per_step = wt_bytes(final_norm_w) + lm_head_weight_bytes;
    routed_expert_bytes_per_layer.assign(static_cast<std::size_t>(L), 0ULL);
    std::uint64_t sum_mla = 0ULL, sum_sh = 0ULL, sum_hc = 0ULL, sum_eng = 0ULL;
    std::uint64_t n_eng = 0ULL;
    const std::uint64_t n_exp =
        static_cast<std::uint64_t>(std::max(1, cfg.n_routed_experts));
    for (std::int32_t l = 0; l < L; ++l) {
      const auto &blk = layers[static_cast<std::size_t>(l)];
      const std::uint64_t mla_b =
          wt_bytes(blk.wq_a) + wt_bytes(blk.q_norm) + wt_bytes(blk.wq_b) +
          wt_bytes(blk.wkv) + wt_bytes(blk.kv_norm) + wt_bytes(blk.wo_a) +
          wt_bytes(blk.wo_b) + wt_bytes(blk.attn_sink) +
          wt_bytes(blk.comp_wkv) + wt_bytes(blk.comp_wgate) +
          wt_bytes(blk.comp_norm) + wt_bytes(blk.idx_wq_b) +
          wt_bytes(blk.idx_wk) + wt_bytes(blk.idx_k_norm) +
          wt_bytes(blk.idx_weights_proj);
      const std::uint64_t hc_b =
          wt_bytes(blk.attn_norm) + wt_bytes(blk.ffn_norm) +
          wt_bytes(blk.hc_attn_fn) + wt_bytes(blk.hc_attn_scale) +
          wt_bytes(blk.hc_attn_base) + wt_bytes(blk.hc_ffn_fn) +
          wt_bytes(blk.hc_ffn_scale) + wt_bytes(blk.hc_ffn_base);
      const std::uint64_t sh_b =
          wt_bytes(blk.shared_w1) + wt_bytes(blk.shared_w2) +
          wt_bytes(blk.shared_w3);
      const std::uint64_t gate_b =
          wt_bytes(blk.ffn_gate) + wt_bytes(blk.ffn_gate_bias) +
          wt_bytes(blk.ffn_gate_bias_vl);
      const std::uint64_t eng_b =
          wt_bytes(blk.eng_wkv) + wt_bytes(blk.eng_q_w) + wt_bytes(blk.eng_k_w);
      sum_mla += mla_b;
      sum_sh += sh_b;
      sum_hc += hc_b;
      if (blk.has_engram) {
        sum_eng += eng_b;
        ++n_eng;
      }
      dense_backbone_bytes_per_step += mla_b + hc_b + sh_b + gate_b + eng_b;
      const std::uint64_t exp_b =
          wt_bytes(blk.experts_w1) + wt_bytes(blk.experts_w2) +
          wt_bytes(blk.experts_w3);
      routed_expert_bytes_per_layer[static_cast<std::size_t>(l)] = exp_b / n_exp;
    }
    if (L > 0) {
      avg_mla_proj_bytes_per_layer = sum_mla / static_cast<std::uint64_t>(L);
      avg_shared_bytes_per_layer = sum_sh / static_cast<std::uint64_t>(L);
      avg_hc_bytes_per_layer = sum_hc / static_cast<std::uint64_t>(L);
    }
    if (n_eng > 0ULL) {
      avg_engram_proj_bytes_per_layer = sum_eng / n_eng;
    }
  }

  void setup_engram(bool has_engram_file,
                    const std::filesystem::path &engram_path) {
    if (!has_engram_file) {
      has_engram = false;
      return;
    }
    const auto ht_path = resolve_model_file(options, model_dir,
                                            "engram_hash_table",
                                            "engram_hash_table.json");
    if (std::filesystem::is_regular_file(ht_path)) {
      hash_table = load_engram_hash_table_json(ht_path, cfg);
    } else {
      const bool realistic_model =
          (cfg.num_hidden_layers > 4 || cfg.engram_vocab_size > 65536 ||
           cfg.engram_compressed_vocab_size > 65536);
      if (realistic_model &&
          !options.path_overrides.contains("allow_synthetic_engram_hash_table")) {
        throw std::runtime_error(
            "Missing required DeepSeek-V4.1 engram_hash_table.json: " +
            ht_path.string());
      }
      hash_table = build_engram_hash_table(cfg);
    }
    engram_tables.clear();
    engram_table_nvme_bytes = 0;
    const auto eng_art = ArtifactModel::open(engram_path, false);
    for (std::int32_t lid : cfg.engram_layer_ids) {
      const std::string tname =
          "layers." + std::to_string(lid) + ".engram.embed";
      auto tbl = DeepSeekEngramTable::from_artifact(eng_art, tname);
      engram_table_nvme_bytes += tbl->table_bytes();
      engram_tables.push_back(std::move(tbl));
    }
    const std::size_t n_cols =
        static_cast<std::size_t>(std::max(1, hash_table.n_hash_cols));
    engram_max_rows_per_step = static_cast<std::uint32_t>(
        std::max<std::uint32_t>(prefill_chunk_base, 512U) * n_cols);
    const bool disable_se =
        mivt_flags.disable_shared_event_engram ||
        options.path_overrides.contains("disable_shared_event_engram");
    engram_bridge = std::make_unique<DeepSeekEngramSharedEventBridge>(
        context, kernel_dir, engram_tables, engram_max_rows_per_step,
        disable_se, !disable_engram_overlap);
    has_engram = true;
  }

  void drain_and_clear_engram_prefetch(SlotState *only_slot = nullptr) {
    if (!prefetched_engram.valid) {
      return;
    }
    if (only_slot != nullptr && prefetched_engram.slot != only_slot) {
      return;
    }
    const std::uint64_t sid = prefetched_engram.step_id;
    prefetched_engram.valid = false;
    prefetched_engram.slot = nullptr;
    prefetched_engram.tokens.clear();
    if (engram_bridge != nullptr) {
      engram_bridge->wait_step_complete(sid);
      engram_bridge->discard_step(sid);
    }
  }

  id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> fn =
        [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (fn == nil) {
      throw std::runtime_error(std::string("Missing Metal function: ") + name);
    }
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
      const char *msg = err ? [[err localizedDescription] UTF8String] : "unknown";
      throw std::runtime_error(std::string("PSO compile failed for ") + name +
                               ": " + msg);
    }
    return pso;
  }

  id<MTLLibrary> load_lib(const char *filename) {
    NSError *err = nil;
    const auto p = kernel_dir / filename;
    NSURL *url =
        [NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]];
    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
    if (lib == nil) {
      const char *msg = err ? [[err localizedDescription] UTF8String] : "unknown";
      throw std::runtime_error("Failed to load metallib " + p.string() + ": " +
                               msg);
    }
    return lib;
  }

  void compile_pipelines() {
    id<MTLLibrary> lib_be = load_lib("omlx_m5_deepseek_v41_backend.metallib");
    id<MTLLibrary> lib_hc = load_lib("omlx_m5_deepseek_v41_hc.metallib");
    id<MTLLibrary> lib_gate = load_lib("omlx_m5_deepseek_v41_moe_gate.metallib");
    id<MTLLibrary> lib_dec = load_lib("omlx_m5_mivt_moe_decode.metallib");
    id<MTLLibrary> lib_ver = load_lib("omlx_m5_mivt_verify_nax.metallib");
    id<MTLLibrary> lib_wx = load_lib("omlx_m5_mivt_wxa8_nax.metallib");
    id<MTLLibrary> lib_w4a8 = load_lib("omlx_m5_w4a8_nax.metallib");

    pso_embed_q8 = make_pso(lib_be, "dsv41_embed_q8_to_hc_f32");
    pso_embed_direct = make_pso(lib_be, "dsv41_embed_direct_to_hc_f32");
    pso_q8_gather = make_pso(lib_be, "dsv41_q8_g64_gather_f32");
    pso_hc_mix_proj = make_pso(lib_be, "dsv41_hc_mix_proj_f32");
    pso_hc_mix_proj_splitk = make_pso(lib_be, "dsv41_hc_mix_proj_splitk_f32");
    pso_hc_mix_proj_splitk_smallm =
        make_pso(lib_be, "dsv41_hc_mix_proj_splitk_smallm_f32");
    pso_hc_mix_proj_v5_4out =
        make_pso(lib_be, "dsv41_hc_mix_proj_v5_4out_f32");
    pso_hc_mix_proj_prefill =
        make_pso(lib_be, "dsv41_hc_mix_proj_prefill_f32");
    pso_hc_split_sinkhorn = make_pso(lib_hc, "dsv41_hc_split_sinkhorn_f32");
    pso_hc_split_sinkhorn_splitk = make_pso(lib_be, "dsv41_hc_split_sinkhorn_splitk_f32");
    pso_hc_split_sinkhorn_v5_sk8 =
        make_pso(lib_be, "dsv41_hc_split_sinkhorn_v5_sk8_f32");
    pso_hc_pre_rmsnorm = make_pso(lib_be, "dsv41_hc_pre_rmsnorm_bf16w_f32");
    pso_hc_post = make_pso(lib_hc, "dsv41_hc_post_f32");
    pso_hc_post_vec4 = make_pso(lib_be, "dsv41_hc_post_vec4_f32");
    pso_hc_post_collapse_rmsnorm =
        make_pso(lib_be, "dsv41_hc_post_collapse_rmsnorm_f32");
    pso_hc_pcr_v5_p1 =
        make_pso(lib_be, "dsv41_hc_post_collapse_rmsnorm_v5_p1_16tg_f32");
    pso_hc_pcr_v5_p2 =
        make_pso(lib_be, "dsv41_hc_post_collapse_rmsnorm_v5_p2_16tg_f32");
    pso_rmsnorm = make_pso(lib_be, "dsv41_rmsnorm_bf16w_f32");
    pso_rmsnorm_rope = make_pso(lib_be, "dsv41_rmsnorm_rope_bf16w_f32");
    pso_bf16_to_f32 = make_pso(lib_be, "dsv41_bf16_to_f32");
    pso_f32_to_bf16 = make_pso(lib_be, "dsv41_f32_to_bf16");
    pso_add_f32 = make_pso(lib_be, "dsv41_add_f32");
    pso_fwht64 = make_pso(lib_be, "dsv41_fwht64_f32");
    pso_q8_gemv = make_pso(lib_be, "dsv41_q8_g64_gemv_f32");
    pso_q8_gemv_v5_1row = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_1row_128t_f32");
    pso_q8_gemv_v5_2row = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_2row_128t_f32");
    pso_q8_v5_1row_m2 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_1row_m2_f32");
    pso_q8_v5_1row_m3 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_1row_m3_f32");
    pso_q8_v5_1row_m4 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_1row_m4_f32");
    pso_q8_v5_1row_m6 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_1row_m6_f32");
    pso_q8_v5_2row_m2 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_2row_m2_f32");
    pso_q8_v5_2row_m3 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_2row_m3_f32");
    pso_q8_v5_2row_m4 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_2row_m4_f32");
    pso_q8_v5_2row_m6 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_2row_m6_f32");
    pso_q8_v5_4row_m3 = make_pso(lib_be, "dsv41_q8_g64_gemv_v5_4row_m3_f32");
    pso_m4_v5_coal4_fwht_m2 = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_v5_coal4_fwht_m2_f32");
    pso_m4_v5_coal8_fwht_m3 = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_v5_coal8_fwht_m3_f32");
    pso_m4_v5_coal8_fwht_m4 = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_v5_coal8_fwht_m4_f32");
    pso_m4_swiglu_v5_coal4_fwht_m2 = make_pso(lib_be, "dsv41_mivfp4_nax_v2_swiglu_v5_coal4_fwht_m2_f32");
    pso_q8_gemv_smallm = make_pso(lib_be, "dsv41_q8_g64_gemv_smallm_f32");
    pso_q8_gemv_smallm_coal16 =
        make_pso(lib_be, "dsv41_q8_g64_gemv_smallm_coal16_f32");
    pso_q8_nax_smallm = make_pso(lib_be, "dsv41_q8_g64_nax_smallm_f32");
    pso_q8_nax_m32_bn64 =
        make_pso(lib_be, "dsv41_q8_g64_nax_m32_bn64_smallm_f32");
    pso_quant_a8 = make_pso(lib_be, "dsv41_quantize_f32_to_a8_g64");
    pso_q8_gemm = make_pso(lib_be, "dsv41_q8_g64_gemm_nax_f32");
    pso_mivfp4_gemv = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_f32");
    pso_mivfp4_gemv_coal16 =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_coal16_f32");
    pso_mivfp4_gemv_v5_coal8_fwht =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_v5_coal8_fwht_f32");
    pso_mivfp4_gemv_v5_coal8_fwht_rope =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_v5_coal8_fwht_rope_f32");
    pso_mivfp4_swiglu_v5_coal4_fwht =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_swiglu_v5_coal4_fwht_f32");
    pso_direct_bf16_v5_1row =
        make_pso(lib_be, "dsv41_direct_bf16_gemv_v5_1row_128t_f32");
    pso_mivfp4_gemv_smallm = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_smallm_f32");
    pso_mivfp4_gemv_smallm_coal16 =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_smallm_coal16_f32");
    pso_mivfp4_nax_smallm =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_smallm_nax_f32");
    pso_mivfp4_nax_smallm_bn64 =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_smallm_nax_bn64_f32");
    pso_mivfp4_swiglu_smallm =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_f32");
    pso_mivfp4_swiglu_smallm_coal16 =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_coal16_f32");
    pso_mivfp4_swiglu_nax_smallm =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_nax_f32");
    pso_splitk_reduce = make_pso(lib_be, "dsv41_splitk_reduce_f32");
    pso_splitk_reduce_swiglu =
        make_pso(lib_be, "dsv41_splitk_reduce_swiglu_f32");
    pso_w4a8_mivfp4_bns16 = make_pso(
        lib_w4a8, "omlx_m5_affine_w4a8_nax_mivfp4_gauss_g64_bm64_bn64_bns16_sk1");
    pso_w4a8_mivfp4_bns32 = make_pso(
        lib_w4a8, "omlx_m5_affine_w4a8_nax_mivfp4_gauss_g64_bm64_bn64_bns32_sk1");
    pso_direct_linear = make_pso(lib_be, "dsv41_direct_linear_f32");
    pso_direct_linear_prefill =
        make_pso(lib_be, "dsv41_direct_linear_prefill_f32");
    pso_direct_linear_bf16_nax =
        make_pso(lib_be, "dsv41_direct_linear_bf16_nax_bn32_f32");
    pso_rope_pos = make_pso(lib_be, "dsv41_rope_interleaved_pos_f32");
    pso_rope_prefill = make_pso(lib_be, "dsv41_rope_interleaved_prefill_f32");
    pso_fp4_act = make_pso(lib_be, "dsv41_fp4_act_quant_e8m0_f32");
    pso_fp4_act_dual = make_pso(lib_be, "dsv41_fp4_act_quant_e8m0_dual_f32_f16");
    pso_fp4_act_coal_bf16 =
        make_pso(lib_be, "dsv41_fp4_act_quant_e8m0_coal_bf16");
    pso_win_kv_write = make_pso(lib_be, "dsv41_window_kv_write_f32");
    pso_comp_pool = make_pso(lib_be, "dsv41_compressor_pool_f32");
    pso_comp_pool_r2_par = make_pso(lib_be, "dsv41_compressor_pool_r2_par_f32");
    pso_comp_pool_r2_tail =
        make_pso(lib_be, "dsv41_compressor_pool_r2_tail_f32");
    pso_comp_kv_store = make_pso(lib_be, "dsv41_compress_kv_store");
    pso_idx_k_store = make_pso(lib_be, "dsv41_indexer_k_store_bf16");
    pso_idx_score = make_pso(lib_be, "dsv41_indexer_score_f32");
    pso_idx_score_nax_bt2 = make_pso(lib_be, "dsv41_indexer_score_nax_fp16_bt2");
    pso_idx_score_nax_bf16_bt2 =
        make_pso(lib_be, "dsv41_indexer_score_nax_bf16_bt2");
    pso_idx_score_nax_cand = make_pso(lib_be, "dsv41_indexer_score_nax_fp16_cand");
    pso_idx_score_nax_bf16_cand =
        make_pso(lib_be, "dsv41_indexer_score_nax_bf16_cand");
    pso_idx_cand = make_pso(lib_be, "dsv41_indexer_cand_blocks_f32");
    pso_idx_cand_r256 = make_pso(lib_be, "dsv41_indexer_cand_blocks_r256_f32");
    pso_idx_cand_r2048 = make_pso(lib_be, "dsv41_indexer_cand_blocks_r2048_f32");
    pso_idx_apply_cand = make_pso(lib_be, "dsv41_indexer_apply_cands_f32");
    pso_idx_topk = make_pso(lib_be, "dsv41_indexer_topk_f32");
    pso_idx_topk_r256 = make_pso(lib_be, "dsv41_indexer_topk_r256_f32");
    pso_idx_topk_r2048 = make_pso(lib_be, "dsv41_indexer_topk_r2048_f32");
    pso_csa2_attn = make_pso(lib_be, "dsv41_csa2_sparse_attn_f32");
    pso_moe_gate = make_pso(lib_gate, "dsv41_moe_gate_route_f32");
    pso_moe_gate_v5 = make_pso(lib_gate, "dsv41_moe_gate_route_v5_f32");
    pso_clamped_swiglu = make_pso(lib_gate, "dsv41_clamped_swiglu_f32");
    pso_verify_bucket = make_pso(lib_be, "dsv41_mivt_verify_bucketize_u32");
    pso_verify_bucket_split =
        make_pso(lib_be, "dsv41_mivt_verify_bucketize_split_u32");
    pso_wxa8_bucket = make_pso(lib_be, "dsv41_mivt_wxa8_bucketize_u32");
    pso_wxa8_bucket_v3 = make_pso(lib_be, "dsv41_mivt_wxa8_bucketize_v3_u32");
    pso_mivt_rmsnorm_rht64 = make_pso(lib_dec, "omlx_m5_mivt_rmsnorm_rht64_f32");
    pso_mivt_rht64_a8 = make_pso(lib_wx, "omlx_m5_mivt_rht64_to_a8_f32");
    pso_mivt_reduce_tokens = make_pso(lib_wx, "omlx_m5_mivt_moe_reduce_tokens_f32");
    pso_engram_gate_inject = make_pso(lib_be, "dsv41_engram_gate_inject_bf16w_f32");
    pso_dspark_tap_mean = make_pso(lib_be, "dsv41_dspark_tap_mean_f32");
    pso_collapse_rms = make_pso(lib_be, "dsv41_collapse_rows_rmsnorm_bf16w_f32");
    pso_argmax = make_pso(lib_be, "dsv41_argmax_f32");
    pso_copy_f32 = make_pso(lib_be, "dsv41_copy_f32");
    pso_mivfp4_swiglu_gemv =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_gemv_f32");
    pso_mivfp4_swiglu_gemv_coal16 =
        make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_gemv_coal16_f32");
    pso_csa2_splitkv = make_pso(lib_be, "dsv41_csa2_sparse_attn_splitkv_f32");
    pso_csa2_reduce = make_pso(lib_be, "dsv41_csa2_sparse_attn_reduce_f32");
    pso_csa2_reg_attn = make_pso(lib_be, "dsv41_csa2_reg_attn_f32");
    pso_csa2_mqa_splitkv = make_pso(lib_be, "dsv41_csa2_mqa_splitkv_f32");
    pso_csa2_mqa_reduce = make_pso(lib_be, "dsv41_csa2_mqa_reduce_f32");
    pso_csa2_mqa_reduce_v5_128t =
        make_pso(lib_be, "dsv41_csa2_mqa_reduce_v5_128t_f32");
    pso_csa2_mqa_singlepass_v5 =
        make_pso(lib_be, "dsv41_csa2_mqa_singlepass_v5_4h_f32");
    pso_mtp_mqa_splitkv = make_pso(lib_be, "dsv41_mtp_mqa_splitkv_f32");
    pso_csa2_nax_prefill = make_pso(lib_be, "dsv41_csa2_nax_prefill_f32");
    pso_csa2_nax_prefill_k16 = make_pso(lib_be, "dsv41_csa2_nax_prefill_k16_f32");
    pso_csa2_nax_prefill_v2_bf16 =
        make_pso(lib_be, "dsv41_csa2_nax_prefill_v2_bf16_f32");
    pso_csa2_nax_prefill_v2_fp4 =
        make_pso(lib_be, "dsv41_csa2_nax_prefill_v2_fp4_f32");
    pso_mivt_row_exact_gu = make_pso(lib_be, "dsv41_mivt_row_exact_gate_up_f32");
    pso_mivt_row_exact_dn = make_pso(lib_be, "dsv41_mivt_row_exact_down_f32");
    pso_markov_gather = make_pso(lib_be, "dsv41_markov_step_gather_f32");
    pso_markov_add_argmax = make_pso(lib_be, "dsv41_markov_add_argmax_f32");
    pso_markov_head_add_argmax_part =
        make_pso(lib_be, "dsv41_markov_head_add_argmax_part_f32");
    pso_markov_argmax_reduce =
        make_pso(lib_be, "dsv41_markov_argmax_reduce_f32");
    pso_verify_win_ring_copy = make_pso(lib_be, "dsv41_verify_win_ring_copy_f32");
    pso_verify_comp_reconstruct =
        make_pso(lib_be, "dsv41_verify_comp_reconstruct_f32");

    const std::array<const char *, 3> fmts = {"t2", "t2p5", "t3"};
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string s = fmts[i];
      pso_mivt_dec_gu_v3[i] = make_pso(
          lib_dec, ("omlx_m5_mivt_moe_gate_up_swiglu_decode_v3_" + s).c_str());
      pso_mivt_dec_dn_v3[i] = make_pso(
          lib_dec, ("omlx_m5_mivt_moe_down_reduce_decode_v3_" + s).c_str());
      pso_mivt_ver8_v4_gu[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_gate_up_swiglu_v4_bm8_" + s).c_str());
      pso_mivt_ver8_v4_dn[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_down_v4_bm8_" + s).c_str());
      pso_mivt_ver8_v5_gu[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_gate_up_swiglu_v5_bm8_" + s).c_str());
      pso_mivt_ver8_v5_dn[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_down_v5_bm8_" + s).c_str());
      pso_mivt_ver_r1_gu[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_gate_up_swiglu_v4_r1_" + s).c_str());
      pso_mivt_ver_r1_dn[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_down_v4_r1_" + s).c_str());
      pso_mivt_ver16_gu[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_gate_up_swiglu_bm16_" + s).c_str());
      pso_mivt_ver16_dn[i] = make_pso(
          lib_ver, ("omlx_m5_mivt_verify_down_bm16_" + s).c_str());
      pso_mivt_wxa8_hot_gu[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm64_" + s).c_str());
      pso_mivt_wxa8_hot_dn[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_down_scatter_bm64_" + s).c_str());
      pso_mivt_wxa8_tail_gu[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_gate_up_swiglu_bm16_" + s).c_str());
      pso_mivt_wxa8_tail_dn[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_down_scatter_bm16_" + s).c_str());
      pso_mivt_wxa8_v2_hot_gu[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v2_gate_up_swiglu_bm64_" + s).c_str());
      pso_mivt_wxa8_v2_hot_dn[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v2_down_scatter_bm64_" + s).c_str());
      pso_mivt_wxa8_v2_tail_gu[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v2_gate_up_swiglu_bm16_" + s).c_str());
      pso_mivt_wxa8_v2_tail_dn[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v2_down_scatter_bm16_" + s).c_str());
      pso_mivt_wxa8_v3_hot_gu[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v3_gate_up_swiglu_bm64_" + s).c_str());
      pso_mivt_wxa8_v3_hot_dn[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v3_down_scatter_bm64_" + s).c_str());
      pso_mivt_wxa8_v3_tail_gu[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v3_gate_up_swiglu_bm32_" + s).c_str());
      pso_mivt_wxa8_v3_tail_dn[i] = make_pso(
          lib_wx, ("omlx_m5_mivt_wxa8_nax_v3_down_scatter_bm32_" + s).c_str());
    }
    pso_mivt_dec_gu_v5_t3 = make_pso(
        lib_dec, "omlx_m5_mivt_moe_gate_up_swiglu_decode_v5_128t_t3");
    pso_mivt_dec_dn_v5_t3 = make_pso(
        lib_dec, "omlx_m5_mivt_moe_down_reduce_decode_v5_flat24_96t_t3");
  }

  void setup_rope_buffers() {
    std::vector<float> f_std, f_yarn;
    compute_yarn_inv_freq(cfg.qk_rope_head_dim, 0, cfg.rope_theta,
                          cfg.rope_scaling_factor, cfg.rope_yarn_beta_fast,
                          cfg.rope_yarn_beta_slow, f_std);
    compute_yarn_inv_freq(cfg.qk_rope_head_dim,
                          cfg.rope_original_max_position_embeddings,
                          cfg.compress_rope_theta, cfg.rope_scaling_factor,
                          cfg.rope_yarn_beta_fast, cfg.rope_yarn_beta_slow,
                          f_yarn);
    inv_freq_std_buf = new_shared_buf(device, f_std.size() * sizeof(float));
    inv_freq_yarn_buf = new_shared_buf(device, f_yarn.size() * sizeof(float));
    std::memcpy([inv_freq_std_buf contents], f_std.data(),
                f_std.size() * sizeof(float));
    std::memcpy([inv_freq_yarn_buf contents], f_yarn.data(),
                f_yarn.size() * sizeof(float));
  }

  void allocate_workspace(std::uint32_t need_rows, std::uint32_t need_c,
                          std::uint32_t need_logit_rows = 0U) {
    static constexpr std::uint64_t kMaxIdxScoreCells = 32ULL * 1024ULL * 1024ULL;
    const std::uint32_t rows = std::max(need_rows, 16U);
    const std::uint32_t max_c = std::max(need_c, 64U);
    const std::uint64_t need_idx_cells =
        static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(max_c);
    const std::uint64_t need_score_cells =
        std::min<std::uint64_t>(need_idx_cells, kMaxIdxScoreCells);
    const bool need_cand_byte_mask = (!is_apple10 || disable_nax_indexer || row_exact_mode);
    const std::int32_t c_src_l_alloc = cfg.candidate_source_layer_id;
    const std::uint64_t c_src_max_comp =
        (c_src_l_alloc >= 0 &&
         static_cast<std::size_t>(c_src_l_alloc) < cfg.compress_ratios.size() &&
         cfg.compress_ratios[static_cast<std::size_t>(c_src_l_alloc)] > 0)
            ? (max_context / static_cast<std::uint64_t>(
                                 cfg.compress_ratios[static_cast<std::size_t>(c_src_l_alloc)]))
            : max_context;
    const std::uint64_t need_cand_mask_cells =
        need_cand_byte_mask
            ? std::max<std::uint64_t>(need_idx_cells, static_cast<std::uint64_t>(rows) * c_src_max_comp)
            : 64ULL;
    const std::uint32_t lrows =
        std::max<std::uint32_t>(need_logit_rows, std::min(rows, 16U));
    if (ws_max_rows > 0U && rows <= ws_max_rows && lrows <= ws_max_logit_rows) {
      if (need_score_cells > ws_idx_score_cells) {
        ws_idx_score_cells = need_score_cells;
        ws_idx_scores = new_private_buf(device, ws_idx_score_cells * sizeof(float));
      }
      if (need_cand_byte_mask && need_cand_mask_cells > ws_cand_mask_cells) {
        ws_cand_mask_cells = need_cand_mask_cells;
        const std::int32_t c_src_l = cfg.candidate_source_layer_id;
        if (c_src_l >= 0 &&
            static_cast<std::size_t>(c_src_l) < ws_shared_cands.size()) {
          ws_shared_cands[static_cast<std::size_t>(c_src_l)] =
              new_private_buf(device, ws_cand_mask_cells);
        }
      }
      ws_max_idx_cells = std::max(ws_max_idx_cells, need_idx_cells);
      return;
    }
    ws_max_rows = std::max(ws_max_rows, rows);
    ws_max_idx_cells = std::max(ws_max_idx_cells, need_idx_cells);
    ws_max_logit_rows = std::max(ws_max_logit_rows, lrows);

    const std::uint64_t R = ws_max_rows;
    const std::uint64_t H = static_cast<std::uint64_t>(cfg.hidden_size);
    const std::uint64_t HC = static_cast<std::uint64_t>(cfg.hc_mult);
    const std::uint64_t HD = static_cast<std::uint64_t>(cfg.head_dim);
    const std::uint64_t NH = static_cast<std::uint64_t>(cfg.num_attention_heads);
    const std::uint64_t Q_DIM = NH * HD;
    const std::uint64_t O_IN =
        static_cast<std::uint64_t>(cfg.o_groups * cfg.o_lora_rank);
    const std::uint64_t INTER = static_cast<std::uint64_t>(cfg.moe_intermediate_size);
    const std::uint64_t P_H = align_up64(H, 64ULL);
    const std::uint64_t P_I = align_up64(INTER, 64ULL);
    const std::uint64_t n_tgt_ws = static_cast<std::uint64_t>(
        std::max<std::size_t>(1, cfg.dspark_target_layer_ids.size()));
    std::uint64_t MAX_ROT_K = std::max<std::uint64_t>(
        {P_H, P_I, O_IN, align_up64(n_tgt_ws * H, 64ULL)});
    if (!layers.empty() && layers[0].wo_a.is_mivfp4()) {
      MAX_ROT_K = std::max<std::uint64_t>(MAX_ROT_K, Q_DIM);
    }
    if (!layers.empty() && layers[0].wq_b.is_mivfp4()) {
      MAX_ROT_K = std::max<std::uint64_t>(
          MAX_ROT_K, align_up64(static_cast<std::uint64_t>(cfg.q_lora_rank), 64ULL));
    }
    const std::uint64_t MAX_SHARED_ROT_K = align_up64(
        std::max<std::uint64_t>(
            {P_H, P_I, static_cast<std::uint64_t>(cfg.q_lora_rank)}),
        64ULL);
    const std::uint64_t MAX_K =
        std::max<std::uint64_t>({P_H, P_I, Q_DIM, O_IN, MAX_ROT_K});
    const std::uint64_t TOPK = static_cast<std::uint64_t>(cfg.num_experts_per_tok);
    const std::uint64_t E = static_cast<std::uint64_t>(cfg.n_routed_experts);
    const std::uint64_t MAX_ASSIGN =
        R * TOPK + 7ULL * std::min(E, R * TOPK) + 64ULL;
    const std::uint64_t MID_ROT_ASSIGN =
        row_exact_mode
            ? MAX_ASSIGN
            : std::min<std::uint64_t>(
                  MAX_ASSIGN, 16ULL * TOPK + 7ULL * std::min(E, 16ULL * TOPK) + 64ULL);
    const std::uint64_t MP = align_up64(R, 64ULL);
    const std::uint64_t MID_MP = align_up64(MAX_ASSIGN, 64ULL);

    ws_token_ids = new_shared_buf(device, R * sizeof(std::int32_t));
    ws_pos_buf = new_shared_buf(
        device, std::max<std::uint64_t>(262144ULL, 64ULL * R) * sizeof(std::int32_t));
    ws_row_indices = new_shared_buf(device, R * sizeof(std::uint32_t));
    ws_h_stream_buf[0] = new_private_buf(device, R * HC * H * sizeof(float));
    ws_h_stream_buf[1] = new_private_buf(device, R * HC * H * sizeof(float));
    ws_pre_mix = new_private_buf(device, R * HC * sizeof(float));
    ws_hc_mixes = new_private_buf(device, R * (2ULL + HC) * HC * sizeof(float));
    ws_hc_mix_part = new_private_buf(device, R * (2ULL + HC) * HC * 8ULL * 2ULL * sizeof(float));
    ws_hc_col_tmp = new_private_buf(device, std::max<std::uint64_t>(R, 8ULL) * H * sizeof(float));
    ws_hc_part_ss = new_private_buf(device, std::max<std::uint64_t>(R, 8ULL) * 16ULL * sizeof(float));
    ws_splitk_part = new_private_buf(device, 16ULL * 1024ULL * 1024ULL);
    ws_hc_post = new_private_buf(device, R * HC * sizeof(float));
    ws_hc_comb = new_private_buf(device, R * HC * HC * sizeof(float));
    ws_x_in = new_private_buf(device, R * H * sizeof(float));
    ws_x_norm = new_private_buf(device, R * H * sizeof(float));
    ws_x_norm_bf16 = new_private_buf(device, R * H * sizeof(std::uint16_t));
    ws_x_sub = new_private_buf(device, R * H * sizeof(float));
    ws_qa = new_private_buf(device, R * std::max<std::uint64_t>(cfg.q_lora_rank, H) * sizeof(float));
    ws_qr = new_private_buf(device, R * cfg.q_lora_rank * sizeof(float));
    ws_q = new_private_buf(device, R * Q_DIM * sizeof(float));
    ws_kva = new_private_buf(
        device, R * std::max<std::uint64_t>(HD, P_I) * sizeof(float));
    ws_kv_chunk = new_private_buf(device, R * HD * sizeof(float));
    ws_wo_a_out = new_private_buf(device, R * O_IN * sizeof(float));
    ws_attn_out = new_private_buf(device, R * Q_DIM * sizeof(float));
    ws_c_kv = new_private_buf(device, R * HD * sizeof(float));
    ws_c_sc = new_private_buf(device, R * HD * sizeof(float));
    ws_latents = new_private_buf(device, R * HD * sizeof(float));
    ws_idx_k = new_private_buf(device, R * cfg.index_head_dim * sizeof(float));
    ws_idx_q = new_private_buf(device, R * cfg.index_n_heads * cfg.index_head_dim * sizeof(float));
    ws_idx_q_f16 = new_private_buf(
        device, R * cfg.index_n_heads * cfg.index_head_dim * sizeof(std::uint16_t));
    ws_idx_w = new_private_buf(device, R * cfg.index_n_heads * sizeof(float));
    ws_idx_score_cells = std::max(
        ws_idx_score_cells,
        std::min<std::uint64_t>(ws_max_idx_cells, kMaxIdxScoreCells));
    ws_idx_scores = new_private_buf(device, ws_idx_score_cells * sizeof(float));

    const std::size_t L = static_cast<std::size_t>(cfg.num_hidden_layers);
    ws_shared_topk.assign(L, nil);
    ws_shared_cands.assign(L, nil);
    ws_shared_cand_ids.assign(L, nil);
    ws_shared_cand_cnt.assign(L, nil);
    ws_comp_verify_kv.assign(L, nil);
    ws_comp_verify_sc.assign(L, nil);
    ws_verify_win_bak.assign(L, nil);
    ws_verify_comp_bak_kv.assign(L, nil);
    ws_verify_comp_bak_sc.assign(L, nil);
    const std::uint64_t comp_k = static_cast<std::uint64_t>(std::max(1, cfg.index_topk));
    const std::uint64_t max_cand_blks =
        static_cast<std::uint64_t>(std::max(1, cfg.candidate_topk_blocks));
    ws_cand_mask_cells = std::max(ws_cand_mask_cells, need_cand_mask_cells);
    constexpr std::uint64_t kMaxVerifySlots = 16ULL;
    const std::uint64_t mc_bak = std::max<std::uint64_t>(1ULL, max_concurrency);
    for (std::size_t l = 0; l < L; ++l) {
      ws_verify_win_bak[l] = new_private_buf(device, mc_bak * kMaxVerifySlots * HD * sizeof(float));
      if (std::find(cfg.index_source_layer_ids.begin(),
                    cfg.index_source_layer_ids.end(),
                    static_cast<std::int32_t>(l)) !=
          cfg.index_source_layer_ids.end()) {
        ws_shared_topk[l] =
            new_private_buf(device, R * comp_k * sizeof(std::int32_t));
      }
      if (static_cast<std::int32_t>(l) == cfg.candidate_source_layer_id) {
        ws_shared_cands[l] =
            new_private_buf(device, need_cand_byte_mask ? ws_cand_mask_cells : 64ULL);
        ws_shared_cand_ids[l] =
            new_private_buf(device, R * max_cand_blks * sizeof(std::uint32_t));
        ws_shared_cand_cnt[l] =
            new_private_buf(device, R * sizeof(std::uint32_t));
      }
      const std::int32_t ratio =
          (l < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 0;
      if (ratio > 1 && kv_owner_layer[l] == static_cast<std::int32_t>(l)) {
        ws_comp_verify_kv[l] = new_private_buf(device, mc_bak * 16ULL * HD * sizeof(float));
        ws_comp_verify_sc[l] = new_private_buf(device, mc_bak * 16ULL * HD * sizeof(float));
        ws_verify_comp_bak_kv[l] = new_private_buf(
            device, mc_bak * static_cast<std::uint64_t>(ratio) * HD * sizeof(float));
        ws_verify_comp_bak_sc[l] = new_private_buf(
            device, mc_bak * static_cast<std::uint64_t>(ratio) * HD * sizeof(float));
      }
    }
    ws_verify_mtp_win_bak.assign(mtp_layers.size(), nil);
    for (std::size_t m = 0; m < mtp_layers.size(); ++m) {
      ws_verify_mtp_win_bak[m] =
          new_private_buf(device, mc_bak * kMaxVerifySlots * HD * sizeof(float));
    }

    constexpr std::uint64_t kSplitKvMaxRows = 16ULL;
    constexpr std::uint64_t kSplitKvMaxSplits = 32ULL;
    ws_csa2_split_lse = new_private_buf(
        device, kSplitKvMaxRows * NH * kSplitKvMaxSplits * 2ULL * sizeof(float));
    ws_csa2_split_acc = new_private_buf(
        device, kSplitKvMaxRows * NH * kSplitKvMaxSplits * HD * sizeof(float));

    ws_shared_out = new_private_buf(device, R * H * sizeof(float));
    ws_comp_pool_tmp = new_private_buf(device, R * HD * sizeof(float));
    ws_gate_buf = new_private_buf(device, R * align_up64(INTER, 64ULL) * sizeof(float));
    ws_up_buf = new_private_buf(device, R * align_up64(INTER, 64ULL) * sizeof(float));
    ws_rot_buf = new_private_buf(device, R * MAX_ROT_K * sizeof(float));
    ws_shared_rot_buf =
        new_private_buf(device, R * MAX_SHARED_ROT_K * sizeof(float));
    ws_a8_qa = new_private_buf(device, MP * MAX_K);
    ws_a8_sa = new_private_buf(device, (MAX_K / 64ULL) * MP * sizeof(float));
    ws_a8_ra = new_private_buf(device, (MAX_K / 64ULL) * MP * sizeof(float));
    ws_tmp_bf16 = new_private_buf(
        device, MP * std::max<std::uint64_t>(MAX_K, Q_DIM) * sizeof(std::uint16_t));

    ws_moe_logits = new_private_buf(device, R * E * sizeof(float));
    ws_moe_topk_ids = new_private_buf(device, R * TOPK * sizeof(std::int32_t));
    ws_moe_topk_w = new_private_buf(device, R * TOPK * sizeof(float));
    ws_moe_xsum = new_private_buf(device, R * sizeof(float));
    ws_moe_mid_rot = new_private_buf(device, MID_ROT_ASSIGN * P_I * sizeof(float));
    ws_moe_mid_xsum = new_private_buf(device, MAX_ASSIGN * (P_I / 64ULL) * sizeof(float));
    ws_moe_mid_qa = new_private_buf(device, MID_MP * P_I);
    ws_moe_mid_sa = new_private_buf(device, (P_I / 64ULL) * MID_MP * sizeof(float));
    ws_moe_mid_ra = new_private_buf(device, (P_I / 64ULL) * MID_MP * sizeof(float));
    ws_moe_hot_te = new_private_buf(device, MAX_ASSIGN * sizeof(std::uint32_t));
    ws_moe_hot_vr = new_private_buf(device, MAX_ASSIGN * sizeof(std::uint32_t));
    ws_moe_tail_te = new_private_buf(device, MAX_ASSIGN * sizeof(std::uint32_t));
    ws_moe_tail_vr = new_private_buf(device, MAX_ASSIGN * sizeof(std::uint32_t));
    ws_moe_tassign = new_private_buf(device, MAX_ASSIGN * sizeof(std::uint32_t));
    ws_moe_sorted_rw = new_private_buf(device, MAX_ASSIGN * sizeof(float));
    ws_moe_assign_pos = new_private_buf(device, R * TOPK * sizeof(std::uint32_t));
    ws_moe_exp_out = new_private_buf(device, MAX_ASSIGN * P_H * sizeof(float));
    ws_moe_ind_meta = new_shared_buf(device, std::max<std::size_t>(1U, L) * 64ULL);

    const std::uint64_t n_cols = static_cast<std::uint64_t>(
        std::max(1, (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads));
    const std::uint64_t ehd = static_cast<std::uint64_t>(std::max(64, cfg.engram_head_dim));
    ws_eng_bf16_mb = context.make_buffer(R * n_cols * ehd * sizeof(std::uint16_t));
    ws_eng_bf16 = (__bridge id<MTLBuffer>)ws_eng_bf16_mb.native_mtl_buffer();
    ws_eng_f32 = new_private_buf(device, R * n_cols * ehd * sizeof(float));
    ws_eng_kv = new_private_buf(device, R * (HC + 1ULL) * H * sizeof(float));

    const std::uint64_t n_tgt =
        static_cast<std::uint64_t>(std::max<std::size_t>(1, cfg.dspark_target_layer_ids.size()));
    ws_main_hidden = new_shared_buf(device, R * n_tgt * H * sizeof(float));
    ws_mtp_main_x = new_private_buf(device, R * H * sizeof(float));
    const std::uint32_t blk = static_cast<std::uint32_t>(std::max(1, cfg.dspark_block_size));
    ws_mtp_kv_cat =
        new_private_buf(device, (cfg.sliding_window + blk) * HD * sizeof(float));
    ws_mtp_topk = new_shared_buf(
        device, blk * (cfg.sliding_window + blk) * sizeof(std::int32_t));
    const std::uint64_t mrank =
        static_cast<std::uint64_t>(std::max(64, cfg.dspark_markov_rank));
    ws_mtp_markov_emb = new_private_buf(device, blk * mrank * sizeof(float));
    ws_mtp_markov_cur = new_private_buf(device, mrank * sizeof(float));
    ws_mtp_markov_logits = new_private_buf(
        device, std::max<std::uint64_t>(
                    static_cast<std::uint64_t>(cfg.vocab_size) * sizeof(float),
                    49152ULL));
    ws_mtp_conf_in = new_private_buf(device, blk * (H + mrank) * sizeof(float));
    ws_mtp_conf_out = new_shared_buf(device, mc_bak * 256U);
    ws_mtp_seed_tok = new_shared_buf(device, mc_bak * 256U);
    ws_mtp_draft_toks = new_shared_buf(device, mc_bak * 256U);
    ws_mtp_batch_x_norm = new_private_buf(device, mc_bak * blk * H * sizeof(float));

    const std::uint64_t l_rows = static_cast<std::uint64_t>(ws_max_logit_rows);
    ws_logits_f32 = new_shared_buf(
        device, l_rows * static_cast<std::uint64_t>(cfg.vocab_size) * sizeof(float));
    const std::uint32_t sampler_rows = std::min<std::uint32_t>(ws_max_logit_rows, 128U);
    ws_logits_bf16_mb = context.make_buffer(
        static_cast<std::uint64_t>(sampler_rows) *
        static_cast<std::uint64_t>(cfg.vocab_size) * sizeof(std::uint16_t));
    ws_logits_bf16 = (__bridge id<MTLBuffer>)ws_logits_bf16_mb.native_mtl_buffer();
    ws_argmax_out = new_shared_buf(device, l_rows * sizeof(std::int32_t));
    ws_dummy_norm = new_shared_buf(device, 256U);
    ws_dummy_opt = new_shared_buf(device, 256U);

    pos_sampler = std::make_unique<PositionKeyedSampler>(
        context, ws_logits_bf16_mb, static_cast<std::uint32_t>(cfg.vocab_size),
        sampler_rows, kernel_dir);
  }

  void ensure_slot_allocated(SlotState &s) {
    if (s.allocated) {
      return;
    }
    const std::size_t L = static_cast<std::size_t>(cfg.num_hidden_layers);
    s.win_kv_cache.assign(L, nil);
    s.compress_kv_cache.assign(L, nil);
    s.index_k_cache.assign(L, nil);
    s.comp_kv_state.assign(L, nil);
    s.comp_sc_state.assign(L, nil);
    std::uint64_t bytes = 0;

    const std::uint64_t win_bytes =
        static_cast<std::uint64_t>(cfg.sliding_window) * cfg.head_dim * sizeof(float);
    for (std::size_t l = 0; l < L; ++l) {
      s.win_kv_cache[l] = new_shared_buf(device, win_bytes);
      bytes += win_bytes;
      const std::int32_t ratio =
          (l < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 0;
      if (kv_owner_layer[l] == static_cast<std::int32_t>(l) && ratio > 0) {
        const std::uint64_t clen = max_context / static_cast<std::uint32_t>(ratio);
        const std::uint64_t cbytes = clen * compress_record_bytes;
        s.compress_kv_cache[l] = new_shared_buf(device, cbytes);
        bytes += cbytes;
        if (ratio > 1) {
          const std::uint64_t st_bytes =
              static_cast<std::uint64_t>(ratio) * cfg.head_dim * sizeof(float);
          s.comp_kv_state[l] = new_shared_buf(device, st_bytes);
          s.comp_sc_state[l] = new_shared_buf(device, st_bytes);
          bytes += 2ULL * st_bytes;
        }
        if (std::find(cfg.index_source_layer_ids.begin(),
                      cfg.index_source_layer_ids.end(),
                      static_cast<std::int32_t>(l)) !=
            cfg.index_source_layer_ids.end()) {
          const std::uint64_t ik_bytes =
              clen * static_cast<std::uint64_t>(cfg.index_head_dim) * sizeof(std::uint16_t);
          s.index_k_cache[l] = new_shared_buf(device, ik_bytes);
          bytes += ik_bytes;
        }
      }
    }
    if (mtp_enabled_cfg) {
      s.mtp_win_kv_cache.resize(mtp_layers.size());
      for (auto &mb : s.mtp_win_kv_cache) {
        mb = new_shared_buf(device, win_bytes);
        bytes += win_bytes;
      }
    }
    s.engram_token_cache.assign(max_context, -1);
    s.allocated_bytes = bytes;
    s.allocated = true;
    reset_slot(s);
  }

  void allocate_slots() {
    slots.resize(max_concurrency);
    for (std::uint32_t i = 0; i < max_concurrency; ++i) {
      slots[i].slot_id = i;
    }
    // Allocate slot 0 eagerly so resident_memory_bytes / initial step is ready.
    ensure_slot_allocated(slots[0]);
  }

  void reset_slot(SlotState &s) {
    drain_and_clear_engram_prefetch(&s);
    s.cur_pos = 0;
    s.mtp_kv_seeded_pos = -1;
    s.decoder_win_valid_from = 0U;
    s.kv_tokens.clear();
    s.prompt_and_gen_tokens.clear();
    std::fill(s.engram_token_cache.begin(), s.engram_token_cache.end(), -1);
    for (std::size_t l = 0; l < s.comp_sc_state.size(); ++l) {
      if (s.comp_sc_state[l] != nil) {
        float *p = static_cast<float *>([s.comp_sc_state[l] contents]);
        const std::size_t n = [s.comp_sc_state[l] length] / sizeof(float);
        std::fill_n(p, n, -std::numeric_limits<float>::infinity());
      }
    }
  }

  [[nodiscard]] std::uint64_t total_kv_bytes() const noexcept {
    std::uint64_t sum = 0;
    for (const auto &s : slots) {
      sum += s.allocated_bytes;
    }
    return sum;
  }

  [[nodiscard]] std::uint64_t total_workspace_bytes() const noexcept {
    const std::array<id<MTLBuffer>, 43> bufs = {
        ws_token_ids,     ws_pos_buf,        ws_row_indices,    ws_h_stream_buf[0],
        ws_h_stream_buf[1], ws_pre_mix,      ws_hc_mixes,       ws_hc_post,
        ws_hc_comb,       ws_x_in,           ws_x_norm,         ws_x_sub,
        ws_qa,            ws_qr,             ws_q,              ws_kva,
        ws_kv_chunk,      ws_wo_a_out,       ws_attn_out,       ws_c_kv,
        ws_c_sc,          ws_latents,        ws_idx_k,          ws_idx_q,
        ws_idx_q_f16,     ws_idx_w,          ws_idx_scores,     ws_shared_out,
        ws_comp_pool_tmp, ws_gate_buf,       ws_up_buf,         ws_rot_buf,
        ws_shared_rot_buf, ws_a8_qa,         ws_a8_sa,          ws_a8_ra,
        ws_tmp_bf16,      ws_logits_f32,     ws_csa2_split_lse, ws_csa2_split_acc,
        ws_splitk_part,   ws_hc_col_tmp,     ws_hc_part_ss,
    };
    std::uint64_t tot = 0;
    for (id<MTLBuffer> b : bufs) {
      if (b != nil) tot += [b length];
    }
    return tot;
  }

  // -------------------------------------------------------------------------
  // Primitive Metal encoders (operate strictly inside caller-owned `cb`)
  // -------------------------------------------------------------------------

  void set_plane(id<MTLComputeCommandEncoder> enc, const PlaneRef &pr,
                 NSUInteger idx) const {
    [enc setBuffer:pr.buf offset:pr.offset atIndex:idx];
  }

  void encode_add_f32(ComputeStream &cs, id<MTLBuffer> a, id<MTLBuffer> b,
                      id<MTLBuffer> out, std::uint32_t count) const {
    id<MTLComputeCommandEncoder> enc = cs.next_compute();
    [enc setComputePipelineState:pso_add_f32];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc setBytes:&count length:sizeof(count) atIndex:3];
    const NSUInteger gx = (count + 255U) / 256U;
    [enc dispatchThreadgroups:MTLSizeMake(std::max<NSUInteger>(1, gx), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_bf16_to_f32(ComputeStream &cs, id<MTLBuffer> src,
                          id<MTLBuffer> dst, std::uint32_t count) const {
    id<MTLComputeCommandEncoder> enc = cs.next_compute();
    [enc setComputePipelineState:pso_bf16_to_f32];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    const NSUInteger gx = (count + 255U) / 256U;
    [enc dispatchThreadgroups:MTLSizeMake(std::max<NSUInteger>(1, gx), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_f32_to_bf16(ComputeStream &cs, id<MTLBuffer> src,
                          id<MTLBuffer> dst, std::uint32_t count) const {
    id<MTLComputeCommandEncoder> enc = cs.next_compute();
    [enc setComputePipelineState:pso_f32_to_bf16];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    const NSUInteger gx = (count + 255U) / 256U;
    [enc dispatchThreadgroups:MTLSizeMake(std::max<NSUInteger>(1, gx), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_copy_f32(ComputeStream &cs, id<MTLBuffer> src, NSUInteger src_off,
                       id<MTLBuffer> dst, NSUInteger dst_off,
                       std::uint32_t count, bool need_barrier = true) const {
    if (count == 0U) return;
    Dsv41CopyParamsHost cp{count};
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_copy_f32];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    const NSUInteger gx = (count + 255U) / 256U;
    [enc dispatchThreadgroups:MTLSizeMake(std::max<NSUInteger>(1, gx), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_rmsnorm(ComputeStream &cs, id<MTLBuffer> x,
                      const MatWeightRef &nw, id<MTLBuffer> out_f32,
                      std::uint32_t rows, std::uint32_t dim, float eps,
                      bool need_barrier = true) const {
    Dsv41RmsNormParamsHost p{rows, dim, 0U, eps};
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_rmsnorm];
    [enc setBuffer:x offset:0 atIndex:0];
    set_plane(enc, nw.p0, 1);
    [enc setBuffer:out_f32 offset:0 atIndex:2];
    [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_linear_fwht64_only(ComputeStream &cs, id<MTLBuffer> x,
                                 const MatWeightRef &w, id<MTLBuffer> rot_dst,
                                 std::uint32_t rows,
                                 bool need_barrier = true) const {
    const std::uint32_t k_in_raw = static_cast<std::uint32_t>(w.cols);
    const std::uint32_t k_rot = align_up(k_in_raw, 64U);
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_fwht64];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:rot_dst offset:0 atIndex:1];
    [enc setBytes:&k_rot length:sizeof(k_rot) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(k_rot / 64U, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }

  static constexpr std::uint64_t kSplitKSliceBudgetBytes =
      8ULL * 1024ULL * 1024ULL;

  [[nodiscard]] bool use_q8_m32_bn64(std::uint32_t n_per_g,
                                     std::uint32_t o_groups,
                                     std::uint32_t rows) const noexcept {
    const std::uint32_t n_total = n_per_g * o_groups;
    // Round-4 M5U winners: wo_a (og=8, N_total=8192) uses m32_bn64 for M=2..8;
    // lm_head (N>=65536) uses m32_bn64 for M>=3 (M=2 stays on sk4 sk=1 at 1,059 GB/s).
    return (pso_q8_nax_m32_bn64 != nil) && (rows >= 2U) &&
           (n_per_g >= 1024U) && ((n_per_g & 63U) == 0U || n_per_g >= 65536U) &&
           (n_total >= 8192U) && !((n_total >= 65536U) && (rows <= 2U));
  }

  [[nodiscard]] std::uint32_t choose_q8_smallm_splitk(
      std::uint32_t n_per_g, std::uint32_t o_groups, std::uint32_t k_in_raw,
      std::uint32_t rows) const noexcept {
    if (ws_splitk_part == nil) {
      return 1U;
    }
    const std::uint32_t n_total = n_per_g * o_groups;
    const std::uint32_t k_groups = k_in_raw >> 6U;
    std::uint32_t sk = 1U;
    if (use_q8_m32_bn64(n_per_g, o_groups, rows)) {
      if (n_total >= 65536U) {
        sk = (rows >= 5U) ? 4U : 2U;  // lm_head: M=4 sk=2 (978 GB/s), M=6/8 sk=4 (913/846 GB/s)
      } else {
        sk = 4U;  // wo_a: M=2/4/6 sk=4 (839/786/738 GB/s)
      }
    } else if (n_total >= 65536U) {
      sk = 1U;  // lm_head M=2: sk=1 (1,059 GB/s)
    } else if (k_groups >= 40U) {
      sk = 8U;  // wq_a / wkv: sk=8 across M=2..8
    } else {
      sk = (rows >= 4U) ? 4U : 2U;  // idx_wq_b: M=2 sk=2, M=4/6 sk=4
    }
    while (sk > 1U &&
           (k_groups < sk * 4U ||
            static_cast<std::uint64_t>(sk) * rows * n_total * sizeof(float) >
                kSplitKSliceBudgetBytes)) {
      sk >>= 1U;
    }
    return sk;
  }

  void encode_splitk_reduce(ComputeStream &cs, id<MTLBuffer> part_buf,
                            std::size_t part_offset, id<MTLBuffer> y,
                            std::uint32_t count, std::uint32_t split_k,
                            bool need_barrier = true) const {
    Dsv41SplitKReduceParamsHost rp{count, split_k};
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_splitk_reduce];
    [enc setBuffer:part_buf offset:part_offset atIndex:0];
    [enc setBuffer:y offset:0 atIndex:1];
    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
    const NSUInteger gx = (((count + 3U) / 4U) + 255U) / 256U;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_splitk_reduce_swiglu(ComputeStream &cs, id<MTLBuffer> part_g,
                                   std::size_t off_g, id<MTLBuffer> part_u,
                                   std::size_t off_u, id<MTLBuffer> y,
                                   std::uint32_t count, std::uint32_t split_k,
                                   float limit,
                                   bool need_barrier = true) const {
    Dsv41SplitKReduceSwigluParamsHost rp{count, split_k, limit};
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_splitk_reduce_swiglu];
    [enc setBuffer:part_g offset:off_g atIndex:0];
    [enc setBuffer:part_u offset:off_u atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    const NSUInteger gx = (((count + 3U) / 4U) + 255U) / 256U;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  std::uint32_t encode_q8_smallm_nax_part(
      ComputeStream &cs, id<MTLBuffer> x, const MatWeightRef &w,
      id<MTLBuffer> dst, std::size_t dst_offset, std::uint32_t rows,
      std::uint32_t o_groups, bool allow_splitk, bool need_barrier) const {
    const std::uint32_t n_total = static_cast<std::uint32_t>(w.rows);
    const std::uint32_t k_in_raw = static_cast<std::uint32_t>(w.cols);
    const std::uint32_t k_padded = static_cast<std::uint32_t>(
        w.padded_k > 0 ? w.padded_k : align_up64(k_in_raw, 64ULL));
    const std::uint32_t n_per_g = n_total / o_groups;
    const bool m32 = use_q8_m32_bn64(n_per_g, o_groups, rows);
    const std::uint32_t sk =
        allow_splitk ? choose_q8_smallm_splitk(n_per_g, o_groups, k_in_raw, rows)
                     : 1U;
    Dsv41Q8SmallMNaxParamsHost p{
        .n_per_group = n_per_g,
        .group_in = k_in_raw,
        .o_groups = o_groups,
        .groups_per_row = k_padded / 64U,
        .q8_out_k = k_padded,
        .rows = rows,
        .y_stride = n_total,
        .split_k = sk,
    };
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:m32 ? pso_q8_nax_m32_bn64 : pso_q8_nax_smallm];
    [enc setBuffer:x offset:0 atIndex:0];
    set_plane(enc, w.p0, 1);
    set_plane(enc, w.p1, 2);
    set_plane(enc, w.p2, 3);
    [enc setBuffer:(sk > 1U ? ws_splitk_part : dst)
            offset:(sk > 1U ? dst_offset : 0U)
           atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    const NSUInteger gx = m32 ? (n_per_g + 63U) / 64U : (n_per_g + 15U) / 16U;
    [enc dispatchThreadgroups:MTLSizeMake(gx, o_groups, sk)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return sk;
  }

  void encode_linear_mivfp4_post_fwht(ComputeStream &cs, id<MTLBuffer> rot_src,
                                      const MatWeightRef &w, id<MTLBuffer> y,
                                      std::uint32_t rows,
                                      bool need_barrier = true,
                                      bool allow_splitk = true,
                                      bool defer_reduce = false,
                                      std::uint32_t *out_sk = nullptr) const {
    if (out_sk != nullptr) *out_sk = 1U;
    const std::uint32_t n_total = static_cast<std::uint32_t>(w.rows);
    const std::uint32_t k_in_raw = static_cast<std::uint32_t>(w.cols);
    const std::uint32_t k_padded = static_cast<std::uint32_t>(
        w.padded_k > 0 ? w.padded_k : align_up64(k_in_raw, 64ULL));
    const std::uint32_t bn = (n_total >= 65536U) ? 32U : 16U;
    const std::uint32_t padded_n = align_up(n_total, bn);
    if (rows == 1U) {
      Dsv41Mivfp4GemvParamsHost p{n_total, k_in_raw, k_padded, bn, padded_n};
      id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
      if (!disable_fast_linear && (bn == 16U || bn == 32U)) {
        [enc setComputePipelineState:pso_mivfp4_gemv_coal16];
        [enc setBuffer:rot_src offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        set_plane(enc, w.p1, 2);
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_total + 15U) / 16U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [enc setComputePipelineState:pso_mivfp4_gemv];
        [enc setBuffer:rot_src offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        set_plane(enc, w.p1, 2);
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_total + 3U) / 4U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    } else if (rows <= 8U && k_in_raw >= 64U && (k_in_raw & 63U) == 0U &&
               (k_padded & 63U) == 0U) {
      if (!disable_smallm_nax && !disable_fast_linear &&
          (bn == 16U || bn == 32U)) {
        const std::uint32_t k_groups = k_padded >> 6U;
        // Round-4 M5U winners:
        // - wq_b (N>=16384): b16_s4 sk=1 (M<=2), b64_s1 sk=2 (M=3..6) / sk=4 (M>=7)
        // - wo_b (K>=4096, allow_splitk): b16_s4 sk=4 (M<=2), b64_s1 sk=8 (M>=4)
        // - shared_w2 (allow_splitk=false): b16_s4 sk=1
        const bool use_bn64 =
            (rows >= 3U) &&
            (n_total >= 16384U || (allow_splitk && k_groups >= 64U && rows >= 4U));
        std::uint32_t sk = 1U;
        if (allow_splitk && ws_splitk_part != nil) {
          if (use_bn64) {
            if (k_groups >= 64U) {
              sk = 8U;
            } else {
              sk = (rows >= 7U && k_groups >= 16U) ? 4U
                   : (k_groups >= 8U ? 2U : 1U);
            }
          } else if (n_total < 16384U) {
            if (rows <= 2U && k_groups >= 64U) sk = 4U;
            else if (k_groups >= 16U) sk = 2U;
          }
          while (sk > 1U &&
                 (k_groups < sk ||
                  static_cast<std::uint64_t>(sk) * rows * n_total *
                          sizeof(float) >
                      kSplitKSliceBudgetBytes)) {
            sk >>= 1U;
          }
        }
        Dsv41Mivfp4SmallMNaxParamsHost p{
            n_total, k_in_raw, k_padded, bn, padded_n, rows, sk};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
        [enc setComputePipelineState:use_bn64 ? pso_mivfp4_nax_smallm_bn64
                                              : pso_mivfp4_nax_smallm];
        [enc setBuffer:rot_src offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        set_plane(enc, w.p1, 2);
        [enc setBuffer:(sk > 1U ? ws_splitk_part : y) offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        const NSUInteger gx =
            use_bn64 ? (n_total + 63U) / 64U : (n_total + 15U) / 16U;
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, sk)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (out_sk != nullptr) *out_sk = sk;
        if (sk > 1U && !defer_reduce) {
          encode_splitk_reduce(cs, ws_splitk_part, 0, y, rows * n_total, sk,
                               true);
        }
        return;
      }
      Dsv41Mivfp4SmallMParamsHost p{n_total, k_in_raw, k_padded, bn, padded_n, rows};
      id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
      if (!disable_fast_linear && (bn == 16U || bn == 32U)) {
        [enc setComputePipelineState:pso_mivfp4_gemv_smallm_coal16];
        [enc setBuffer:rot_src offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        set_plane(enc, w.p1, 2);
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_total + 15U) / 16U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [enc setComputePipelineState:pso_mivfp4_gemv_smallm];
        [enc setBuffer:rot_src offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        set_plane(enc, w.p1, 2);
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_total + 3U) / 4U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    } else {
      const std::uint32_t mp = align_up(rows, 64U);
      Dsv41QuantA8ParamsHost qp{rows, k_in_raw, k_padded, mp};
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
        [enc setComputePipelineState:pso_quant_a8];
        [enc setBuffer:rot_src offset:0 atIndex:0];
        [enc setBuffer:ws_a8_qa offset:0 atIndex:1];
        [enc setBuffer:ws_a8_sa offset:0 atIndex:2];
        [enc setBuffer:ws_a8_ra offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(k_padded / 64U, mp, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      W4A8LinearParamsHost lp{
          .n = n_total,
          .k = k_padded,
          .mp = mp,
          .rows = rows,
          .padded_n = padded_n,
          .row_offset = 0U,
          .out_stride = n_total,
          .reserved = 0U,
      };
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:(bn == 32U) ? pso_w4a8_mivfp4_bns32
                                                : pso_w4a8_mivfp4_bns16];
        [enc setBuffer:ws_a8_qa offset:0 atIndex:0];
        [enc setBuffer:ws_a8_sa offset:0 atIndex:1];
        [enc setBuffer:ws_a8_ra offset:0 atIndex:2];
        set_plane(enc, w.p0, 3);
        set_plane(enc, w.p1, 4);
        [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n_total + 63U) / 64U,
                                              (rows + 63U) / 64U, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      encode_bf16_to_f32(cs, ws_tmp_bf16, y, rows * n_total);
    }
  }

  id<MTLComputePipelineState> pick_q8_v5_multi(
      std::uint32_t rows, std::uint32_t n_per_g, std::uint32_t o_groups,
      std::uint32_t k_in_raw, std::uint32_t k_padded,
      std::uint32_t &out_div) const noexcept {
    if (disable_batch_gemv_v5 || disable_gemv_v5 || disable_fast_linear ||
        row_exact_mode || k_in_raw < 64U || (k_in_raw & 63U) != 0U ||
        (k_padded & 63U) != 0U) {
      return nil;
    }
    if (o_groups == 1U && n_per_g <= 512U) {
      if (rows == 2U) { out_div = 2U; return pso_q8_v5_2row_m2; }
      if (rows == 3U) { out_div = 1U; return pso_q8_v5_1row_m3; }
      if (rows == 4U) { out_div = 1U; return pso_q8_v5_1row_m4; }
      if (rows == 6U) { out_div = 1U; return pso_q8_v5_1row_m6; }
    } else if (o_groups == 1U && n_per_g <= 2048U) {
      if (rows == 2U) { out_div = 1U; return pso_q8_v5_1row_m2; }
      if (rows == 3U) { out_div = 1U; return pso_q8_v5_1row_m3; }
      if (rows == 4U) { out_div = 2U; return pso_q8_v5_2row_m4; }
      if (rows == 6U) { out_div = 2U; return pso_q8_v5_2row_m6; }
    } else if (o_groups > 1U && n_per_g <= 2048U) {
      if (rows == 2U) { out_div = 1U; return pso_q8_v5_1row_m2; }
      if (rows == 3U) { out_div = 2U; return pso_q8_v5_2row_m3; }
    } else if (o_groups == 1U && n_per_g >= 65536U) {
      if (rows == 2U) { out_div = 1U; return pso_q8_v5_1row_m2; }
      if (rows == 3U) { out_div = 4U; return pso_q8_v5_4row_m3; }
    }
    return nil;
  }

  void encode_linear(ComputeStream &cs, id<MTLBuffer> x,
                     const MatWeightRef &w, id<MTLBuffer> y,
                     std::uint32_t rows, std::uint32_t o_groups = 1U,
                     float out_scale = 1.0F, bool need_barrier = true,
                     id<MTLBuffer> custom_rot_buf = nil) const {
    const std::uint32_t n_total = static_cast<std::uint32_t>(w.rows);
    const std::uint32_t k_in_raw = static_cast<std::uint32_t>(w.cols);
    const std::uint32_t k_padded = static_cast<std::uint32_t>(
        w.padded_k > 0 ? w.padded_k : align_up64(k_in_raw, 64ULL));

    if (w.is_direct()) {
      Dsv41DirectLinearParamsHost p{rows, n_total, k_in_raw, w.is_f32() ? 1U : 0U,
                                    out_scale};
      id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
      if (rows == 1U && !w.is_f32() && !disable_gemv_v5 && !disable_fast_linear &&
          !row_exact_mode && k_in_raw >= 8U && (k_in_raw & 7U) == 0U &&
          pso_direct_bf16_v5_1row != nil) {
        [enc setComputePipelineState:pso_direct_bf16_v5_1row];
        [enc setBuffer:x offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_total, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else if (rows >= 16U && (k_in_raw & 3U) == 0U) {
        [enc setComputePipelineState:pso_direct_linear_prefill];
        [enc setBuffer:x offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger gx = (n_total + 7U) / 8U;
        const NSUInteger gy = (rows + 7U) / 8U;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [enc setComputePipelineState:pso_direct_linear];
        [enc setBuffer:x offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger gx = (n_total + 3U) / 4U;
        [enc dispatchThreadgroups:MTLSizeMake(gx, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      return;
    }

    if (w.is_q8()) {
      if (rows == 1U) {
        const std::uint32_t n_per_g = n_total / o_groups;
        const std::uint32_t q8_out_k = k_padded;
        Dsv41Q8GemvParamsHost p{
            .n_per_group = n_per_g,
            .group_in = k_in_raw,
            .o_groups = o_groups,
            .groups_per_row = q8_out_k / 64U,
            .q8_out_k = q8_out_k,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
        const bool use_q8_v5 = !disable_gemv_v5 && !disable_fast_linear &&
                               !row_exact_mode && k_in_raw >= 64U &&
                               (k_in_raw & 63U) == 0U && (q8_out_k & 63U) == 0U;
        if (use_q8_v5 && n_per_g <= 512U && pso_q8_gemv_v5_1row != nil) {
          [enc setComputePipelineState:pso_q8_gemv_v5_1row];
          [enc setBuffer:x offset:0 atIndex:0];
          set_plane(enc, w.p0, 1);
          set_plane(enc, w.p1, 2);
          set_plane(enc, w.p2, 3);
          [enc setBuffer:y offset:0 atIndex:4];
          [enc setBytes:&p length:sizeof(p) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(n_per_g, o_groups, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_q8_v5 && n_per_g <= 4096U && pso_q8_gemv_v5_2row != nil) {
          [enc setComputePipelineState:pso_q8_gemv_v5_2row];
          [enc setBuffer:x offset:0 atIndex:0];
          set_plane(enc, w.p0, 1);
          set_plane(enc, w.p1, 2);
          set_plane(enc, w.p2, 3);
          [enc setBuffer:y offset:0 atIndex:4];
          [enc setBytes:&p length:sizeof(p) atIndex:5];
          const NSUInteger gx = (n_per_g + 1U) / 2U;
          [enc dispatchThreadgroups:MTLSizeMake(gx, o_groups, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_q8_gemv];
          [enc setBuffer:x offset:0 atIndex:0];
          set_plane(enc, w.p0, 1);
          set_plane(enc, w.p1, 2);
          set_plane(enc, w.p2, 3);
          [enc setBuffer:y offset:0 atIndex:4];
          [enc setBytes:&p length:sizeof(p) atIndex:5];
          const NSUInteger gx = (n_per_g + 3U) / 4U;
          [enc dispatchThreadgroups:MTLSizeMake(gx, o_groups, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else if (rows <= 8U && k_in_raw >= 64U && (k_in_raw & 63U) == 0U &&
                 (k_padded & 63U) == 0U) {
        const std::uint32_t n_per_g = n_total / o_groups;
        std::uint32_t q8_div = 1U;
        if (id<MTLComputePipelineState> q8_v5_pso =
                pick_q8_v5_multi(rows, n_per_g, o_groups, k_in_raw, k_padded, q8_div);
            q8_v5_pso != nil) {
          Dsv41Q8SmallMParamsHost p{
              .n_per_group = n_per_g,
              .group_in = k_in_raw,
              .o_groups = o_groups,
              .groups_per_row = k_padded / 64U,
              .q8_out_k = k_padded,
              .rows = rows,
              .y_stride = n_total,
          };
          id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
          [enc setComputePipelineState:q8_v5_pso];
          [enc setBuffer:x offset:0 atIndex:0];
          set_plane(enc, w.p0, 1);
          set_plane(enc, w.p1, 2);
          set_plane(enc, w.p2, 3);
          [enc setBuffer:y offset:0 atIndex:4];
          [enc setBytes:&p length:sizeof(p) atIndex:5];
          const NSUInteger gx = (n_per_g + q8_div - 1U) / q8_div;
          [enc dispatchThreadgroups:MTLSizeMake(gx, o_groups, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          return;
        }
        if (!disable_smallm_nax && !disable_fast_linear) {
          const std::uint32_t sk = encode_q8_smallm_nax_part(
              cs, x, w, y, 0U, rows, o_groups, true, need_barrier);
          if (sk > 1U) {
            encode_splitk_reduce(cs, ws_splitk_part, 0U, y, rows * n_total, sk,
                                 true);
          }
          return;
        }
        const std::uint32_t q8_out_k = k_padded;
        Dsv41Q8SmallMParamsHost p{
            .n_per_group = n_per_g,
            .group_in = k_in_raw,
            .o_groups = o_groups,
            .groups_per_row = q8_out_k / 64U,
            .q8_out_k = q8_out_k,
            .rows = rows,
            .y_stride = n_total,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
        if (!disable_fast_linear) {
          [enc setComputePipelineState:pso_q8_gemv_smallm_coal16];
          [enc setBuffer:x offset:0 atIndex:0];
          set_plane(enc, w.p0, 1);
          set_plane(enc, w.p1, 2);
          set_plane(enc, w.p2, 3);
          [enc setBuffer:y offset:0 atIndex:4];
          [enc setBytes:&p length:sizeof(p) atIndex:5];
          const NSUInteger gx = (n_per_g + 15U) / 16U;
          [enc dispatchThreadgroups:MTLSizeMake(gx, o_groups, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_q8_gemv_smallm];
          [enc setBuffer:x offset:0 atIndex:0];
          set_plane(enc, w.p0, 1);
          set_plane(enc, w.p1, 2);
          set_plane(enc, w.p2, 3);
          [enc setBuffer:y offset:0 atIndex:4];
          [enc setBytes:&p length:sizeof(p) atIndex:5];
          const NSUInteger gx = (n_per_g + 3U) / 4U;
          [enc dispatchThreadgroups:MTLSizeMake(gx, o_groups, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else {
        const std::uint32_t k_act = o_groups * k_in_raw;
        const std::uint32_t pk_act =
            (o_groups == 1U) ? align_up(k_in_raw, 64U) : k_act;
        const std::uint32_t mp = align_up(rows, 64U);
        Dsv41QuantA8ParamsHost qp{rows, k_act, pk_act, mp};
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
          [enc setComputePipelineState:pso_quant_a8];
          [enc setBuffer:x offset:0 atIndex:0];
          [enc setBuffer:ws_a8_qa offset:0 atIndex:1];
          [enc setBuffer:ws_a8_sa offset:0 atIndex:2];
          [enc setBuffer:ws_a8_ra offset:0 atIndex:3];
          [enc setBytes:&qp length:sizeof(qp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(pk_act / 64U, mp, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        const std::uint32_t n_per_g = n_total / o_groups;
        const std::uint32_t act_k_grp =
            (o_groups == 1U) ? align_up(k_in_raw, 64U) : k_in_raw;
        Dsv41Q8GemmParamsHost gp{
            .rows = rows,
            .n = n_per_g,
            .k_in = act_k_grp,
            .group_k = k_padded,
            .mp = mp,
            .y_stride = n_total,
            .o_groups = o_groups,
            .write_mask = 1U,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_q8_gemm];
        [enc setBuffer:ws_a8_qa offset:0 atIndex:0];
        [enc setBuffer:ws_a8_sa offset:0 atIndex:1];
        [enc setBuffer:ws_a8_ra offset:0 atIndex:2];
        set_plane(enc, w.p0, 3);
        set_plane(enc, w.p1, 4);
        set_plane(enc, w.p2, 5);
        [enc setBuffer:y offset:0 atIndex:6];
        [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        const NSUInteger gx = (n_per_g + 63U) / 64U;
        const NSUInteger gy = (rows + 63U) / 64U;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, o_groups)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      return;
    }

    if (w.is_mivfp4()) {
      // MIVFP4 (mivfp4_gauss_g64_s16_v1, fwht64)
      const std::uint32_t bn = (n_total >= 65536U) ? 32U : 16U;
      if (rows == 1U && custom_rot_buf == nil && !disable_gemv_v5 &&
          !disable_fast_linear && !row_exact_mode && (bn == 16U || bn == 32U) &&
          (k_padded & 63U) == 0U && pso_mivfp4_gemv_v5_coal8_fwht != nil) {
        const std::uint32_t padded_n = align_up(n_total, bn);
        Dsv41Mivfp4GemvParamsHost p{n_total, k_in_raw, k_padded, bn, padded_n};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
        [enc setComputePipelineState:pso_mivfp4_gemv_v5_coal8_fwht];
        [enc setBuffer:x offset:0 atIndex:0];
        set_plane(enc, w.p0, 1);
        set_plane(enc, w.p1, 2);
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_total + 7U) / 8U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
      }
      if ((rows == 2U || rows == 3U || rows == 4U) && custom_rot_buf == nil &&
          !disable_batch_gemv_v5 && !disable_gemv_v5 && !disable_fast_linear &&
          !row_exact_mode && (bn == 16U || bn == 32U) && (k_padded & 63U) == 0U &&
          n_total <= 8192U && k_in_raw <= 4096U) {
        id<MTLComputePipelineState> m4_pso =
            (rows == 2U) ? pso_m4_v5_coal4_fwht_m2
                         : ((rows == 3U) ? pso_m4_v5_coal8_fwht_m3
                                         : pso_m4_v5_coal8_fwht_m4);
        if (m4_pso != nil) {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
          const std::uint32_t padded_n = align_up(n_total, bn);
          Dsv41Mivfp4SmallMParamsHost p{n_total, k_in_raw, k_padded, bn, padded_n, rows};
          const NSUInteger gx =
              (rows == 2U) ? (n_total + 3U) / 4U : (n_total + 7U) / 8U;
          [enc setComputePipelineState:m4_pso];
          [enc setBuffer:x offset:0 atIndex:0];
          set_plane(enc, w.p0, 1);
          set_plane(enc, w.p1, 2);
          [enc setBuffer:y offset:0 atIndex:3];
          [enc setBytes:&p length:sizeof(p) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          return;
        }
      }
      id<MTLBuffer> rot_dst = (custom_rot_buf != nil) ? custom_rot_buf : ws_rot_buf;
      encode_linear_fwht64_only(cs, x, w, rot_dst, rows, need_barrier);
      encode_linear_mivfp4_post_fwht(cs, rot_dst, w, y, rows, true);
      return;
    }
    throw std::runtime_error("Unsupported linear format: " + w.format);
  }

  bool use_mega_hc_mix_path(std::uint32_t rows, std::uint32_t hc,
                            std::uint32_t dim, std::uint32_t mix_hc) const noexcept {
    const bool row_ok = (rows == 1U) || (!disable_batch_smallops && rows >= 2U && rows <= 8U);
    return !disable_mega_hc && !disable_fused_hc && !row_exact_mode &&
           row_ok && (hc == 4U) && ((mix_hc & 3U) == 0U) &&
           (mix_hc <= 32U) && (((hc * dim) & 3U) == 0U) &&
           (pso_hc_mix_proj_v5_4out != nil) &&
           (pso_hc_split_sinkhorn_v5_sk8 != nil);
  }

  void encode_hc_mix_only(ComputeStream &cs, const MatWeightRef &hc_fn,
                          std::uint32_t rows, bool need_barrier = true) const {
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t mix_hc = (2U + hc) * hc;
    Dsv41HcMixProjParamsHost p{rows, mix_hc, hc * dim,
                               static_cast<float>(cfg.rms_norm_eps)};
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    if (use_mega_hc_mix_path(rows, hc, dim, mix_hc)) {
      [enc setComputePipelineState:pso_hc_mix_proj_v5_4out];
      [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
      set_plane(enc, hc_fn.p0, 1);
      [enc setBuffer:ws_hc_mix_part offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(mix_hc / 4U, rows, 8)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (!disable_fused_hc && rows >= 2U && rows <= 8U) {
      [enc setComputePipelineState:pso_hc_mix_proj_splitk_smallm];
      [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
      set_plane(enc, hc_fn.p0, 1);
      [enc setBuffer:ws_hc_mix_part offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(mix_hc, 1, 4)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (rows >= 16U) {
      [enc setComputePipelineState:pso_hc_mix_proj_prefill];
      [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
      set_plane(enc, hc_fn.p0, 1);
      [enc setBuffer:ws_hc_mix_part offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(rows, 4, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc setComputePipelineState:pso_hc_mix_proj_splitk];
      [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
      set_plane(enc, hc_fn.p0, 1);
      [enc setBuffer:ws_hc_mix_part offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(mix_hc, rows, 4)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  }

  void encode_hc_sinkhorn_only(ComputeStream &cs, const MatWeightRef &hc_scale,
                               const MatWeightRef &hc_base, std::uint32_t rows,
                               bool need_barrier = true) const {
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t mix_hc = (2U + hc) * hc;
    Dsv41HcSplitSinkhornSplitKParamsHost p{
        rows,
        hc,
        mix_hc,
        hc * dim,
        static_cast<std::uint32_t>(cfg.hc_sinkhorn_iters),
        static_cast<float>(cfg.hc_eps),
        static_cast<float>(cfg.rms_norm_eps)};
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    const bool use_v5 = use_mega_hc_mix_path(rows, hc, dim, mix_hc);
    [enc setComputePipelineState:use_v5 ? pso_hc_split_sinkhorn_v5_sk8
                                        : pso_hc_split_sinkhorn_splitk];
    [enc setBuffer:ws_hc_mix_part offset:0 atIndex:0];
    set_plane(enc, hc_scale.p0, 1);
    set_plane(enc, hc_base.p0, 2);
    [enc setBuffer:ws_pre_mix offset:0 atIndex:3];
    [enc setBuffer:ws_hc_post offset:0 atIndex:4];
    [enc setBuffer:ws_hc_comb offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }

  void encode_hc_pre(ComputeStream &cs, const MatWeightRef &hc_fn,
                     const MatWeightRef &hc_scale, const MatWeightRef &hc_base,
                     const MatWeightRef & /*norm_w*/, std::uint32_t rows,
                     bool first_need_barrier = true) const {
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t mix_hc = (2U + hc) * hc;
    if (((hc * dim) & 3U) == 0U && mix_hc <= 64U && ws_hc_mix_part != nil) {
      encode_hc_mix_only(cs, hc_fn, rows, first_need_barrier);
      encode_hc_sinkhorn_only(cs, hc_scale, hc_base, rows, true);
    } else {
      {
        Dsv41HcMixProjParamsHost p{rows, mix_hc, hc * dim,
                                   static_cast<float>(cfg.rms_norm_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(first_need_barrier);
        [enc setComputePipelineState:pso_hc_mix_proj];
        [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
        set_plane(enc, hc_fn.p0, 1);
        [enc setBuffer:ws_hc_mixes offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(mix_hc, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      {
        Dsv41HcSplitParamsHost p{rows, hc,
                                 static_cast<std::uint32_t>(cfg.hc_sinkhorn_iters),
                                 static_cast<float>(cfg.hc_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_hc_split_sinkhorn];
        [enc setBuffer:ws_hc_mixes offset:0 atIndex:0];
        set_plane(enc, hc_scale.p0, 1);
        set_plane(enc, hc_base.p0, 2);
        [enc setBuffer:ws_pre_mix offset:0 atIndex:3];
        [enc setBuffer:ws_hc_post offset:0 atIndex:4];
        [enc setBuffer:ws_hc_comb offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
    }
  }

  void encode_hc_collapse_norm(ComputeStream &cs,
                               const MatWeightRef &norm_w,
                               std::uint32_t rows,
                               bool need_barrier = true) const {
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    Dsv41HcPreRmsParamsHost p{rows, dim, hc, 0U,
                              static_cast<float>(cfg.rms_norm_eps)};
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_hc_pre_rmsnorm];
    [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
    [enc setBuffer:ws_pre_mix offset:0 atIndex:1];
    set_plane(enc, norm_w.p0, 2);
    [enc setBuffer:ws_x_norm offset:0 atIndex:3];
    [enc setBuffer:ws_x_norm_bf16 offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_hc_post_safe(ComputeStream &cs, id<MTLBuffer> x_sub,
                           std::uint32_t rows) const {
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    if ((dim & 3U) == 0U) {
      Dsv41HcPostVec4ParamsHost p{rows, dim, hc};
      const std::uint32_t total4 = rows * hc * (dim >> 2U);
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:pso_hc_post_vec4];
      [enc setBuffer:x_sub offset:0 atIndex:0];
      [enc setBuffer:cur_h_stream() offset:0 atIndex:1];
      [enc setBuffer:ws_hc_post offset:0 atIndex:2];
      [enc setBuffer:ws_hc_comb offset:0 atIndex:3];
      [enc setBuffer:next_h_stream() offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((total4 + 255U) / 256U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      Dsv41HcMixParamsHost p{rows, dim, hc};
      const std::uint32_t total = rows * hc * dim;
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:pso_hc_post];
      [enc setBuffer:x_sub offset:0 atIndex:0];
      [enc setBuffer:cur_h_stream() offset:0 atIndex:1];
      [enc setBuffer:ws_hc_post offset:0 atIndex:2];
      [enc setBuffer:ws_hc_comb offset:0 atIndex:3];
      [enc setBuffer:next_h_stream() offset:0 atIndex:4];
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((total + 255U) / 256U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    h_stream_idx ^= 1;
  }

  void encode_hc_post_collapse_rmsnorm(ComputeStream &cs, id<MTLBuffer> x_sub,
                                       id<MTLBuffer> x_sub_add_or_nil,
                                       const MatWeightRef &next_norm_w,
                                       std::uint32_t rows,
                                       bool need_barrier = true) const {
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    Dsv41HcPostCollapseParamsHost p{
        .rows = rows,
        .dim = dim,
        .hc_mult = hc,
        .has_x_sub_add = (x_sub_add_or_nil != nil) ? 1U : 0U,
        .eps = static_cast<float>(cfg.rms_norm_eps),
    };
    const bool hc_pcr_row_ok = (rows == 1U) || (!disable_batch_smallops && rows >= 2U && rows <= 8U);
    if (!disable_mega_hc && !disable_fused_hc && !row_exact_mode &&
        hc_pcr_row_ok && (hc == 4U) && (dim >= 64U) && ((dim & 3U) == 0U) &&
        (pso_hc_pcr_v5_p1 != nil) && (pso_hc_pcr_v5_p2 != nil) &&
        (ws_hc_col_tmp != nil) && (ws_hc_part_ss != nil)) {
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
        [enc setComputePipelineState:pso_hc_pcr_v5_p1];
        [enc setBuffer:x_sub offset:0 atIndex:0];
        [enc setBuffer:(x_sub_add_or_nil != nil) ? x_sub_add_or_nil : x_sub
                offset:0
               atIndex:1];
        [enc setBuffer:cur_h_stream() offset:0 atIndex:2];
        [enc setBuffer:ws_hc_post offset:0 atIndex:3];
        [enc setBuffer:ws_hc_comb offset:0 atIndex:4];
        [enc setBuffer:ws_pre_mix offset:0 atIndex:5];
        [enc setBuffer:next_h_stream() offset:0 atIndex:6];
        [enc setBuffer:ws_hc_col_tmp offset:0 atIndex:7];
        [enc setBuffer:ws_hc_part_ss offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(16, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:pso_hc_pcr_v5_p2];
        [enc setBuffer:ws_hc_col_tmp offset:0 atIndex:0];
        [enc setBuffer:ws_hc_part_ss offset:0 atIndex:1];
        set_plane(enc, next_norm_w.p0, 2);
        [enc setBuffer:ws_x_norm offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(16, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      h_stream_idx ^= 1;
      return;
    }
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_hc_post_collapse_rmsnorm];
    [enc setBuffer:x_sub offset:0 atIndex:0];
    [enc setBuffer:(x_sub_add_or_nil != nil) ? x_sub_add_or_nil : x_sub
           offset:0
          atIndex:1];
    [enc setBuffer:cur_h_stream() offset:0 atIndex:2];
    [enc setBuffer:ws_hc_post offset:0 atIndex:3];
    [enc setBuffer:ws_hc_comb offset:0 atIndex:4];
    [enc setBuffer:ws_pre_mix offset:0 atIndex:5];
    set_plane(enc, next_norm_w.p0, 6);
    [enc setBuffer:next_h_stream() offset:0 atIndex:7];
    [enc setBuffer:ws_x_norm offset:0 atIndex:8];
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    h_stream_idx ^= 1;
  }

  NSUInteger append_pos_slice(std::span<const std::int32_t> vals) {
    const std::size_t cap_ints = [ws_pos_buf length] / sizeof(std::int32_t);
    const std::size_t need = ((vals.size() + 63U) / 64U) * 64U;
    if (pos_buf_cursor + need > cap_ints) {
      throw std::runtime_error("ws_pos_buf capacity exceeded in single CB");
    }
    const NSUInteger byte_off =
        static_cast<NSUInteger>(pos_buf_cursor * sizeof(std::int32_t));
    std::int32_t *dst = static_cast<std::int32_t *>([ws_pos_buf contents]);
    std::copy(vals.begin(), vals.end(), dst + pos_buf_cursor);
    pos_buf_cursor += need;
    return byte_off;
  }

  void encode_rope(ComputeStream &cs, id<MTLBuffer> x, bool use_yarn,
                   std::uint32_t bsz, std::uint32_t seq_len,
                   std::uint32_t heads, std::uint32_t stride,
                   std::uint32_t start_pos, bool inverse,
                   id<MTLBuffer> opt_pos_buf = nil,
                   NSUInteger pos_buf_byte_offset = 0,
                   bool need_barrier = true) const {
    const std::uint32_t rd = static_cast<std::uint32_t>(cfg.qk_rope_head_dim);
    Dsv41RopePosParamsHost p{
        .bsz = bsz,
        .seq_len = seq_len,
        .heads = heads,
        .stride = stride,
        .rope_dim = rd,
        .inverse = inverse ? 1U : 0U,
        .start_pos = start_pos,
        .use_pos_buf = (opt_pos_buf != nil) ? 1U : 0U,
    };
    const bool use_rope_pf =
        !disable_indexer_v2 && !row_exact_mode && opt_pos_buf == nil &&
        heads >= 8U && (bsz * seq_len * (rd / 2U)) >= (256U * 80U) &&
        (pso_rope_prefill != nil);
    if (use_rope_pf) {
      const std::uint32_t total = bsz * seq_len * (rd / 2U);
      id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
      [enc setComputePipelineState:pso_rope_prefill];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
             offset:0
            atIndex:1];
      [enc setBytes:&p length:sizeof(p) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((total + 255U) / 256U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return;
    }
    const std::uint32_t total = bsz * seq_len * heads * (rd / 2U);
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_rope_pos];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
           offset:0
          atIndex:1];
    [enc setBuffer:(opt_pos_buf != nil) ? opt_pos_buf : ws_dummy_opt
           offset:(opt_pos_buf != nil) ? pos_buf_byte_offset : 0
          atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((total + 255U) / 256U, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_fp4_act_quant(ComputeStream &cs, id<MTLBuffer> buf,
                            std::uint32_t total_elems,
                            bool need_barrier = true) const {
    const std::uint32_t groups = total_elems / 32U;
    if (groups == 0U) return;
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    [enc setComputePipelineState:pso_fp4_act];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&groups length:sizeof(groups) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((groups + 255U) / 256U, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_indexer_bf16_linear(ComputeStream &cs, id<MTLBuffer> x,
                                  const MatWeightRef &w, id<MTLBuffer> y,
                                  std::uint32_t rows, float out_scale = 1.0F,
                                  bool need_barrier = true) const {
    const std::uint32_t n_total = static_cast<std::uint32_t>(w.rows);
    const std::uint32_t k_in_raw = static_cast<std::uint32_t>(w.cols);
    const std::uint32_t nax_tiles =
        ((n_total + 31U) / 32U) * ((rows + 63U) / 64U);
    if (!disable_indexer_v2 && is_apple10 && !row_exact_mode && w.is_direct() &&
        !w.is_f32() && rows >= 256U && nax_tiles >= 48U && (k_in_raw >= 32U) &&
        ((k_in_raw & 31U) == 0U) && (pso_direct_linear_bf16_nax != nil)) {
      Dsv41DirectLinearParamsHost p{rows, n_total, k_in_raw, 0U, out_scale};
      id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
      [enc setComputePipelineState:pso_direct_linear_bf16_nax];
      [enc setBuffer:x offset:0 atIndex:0];
      set_plane(enc, w.p0, 1);
      [enc setBuffer:y offset:0 atIndex:2];
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((n_total + 31U) / 32U,
                                            (rows + 63U) / 64U, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      return;
    }
    encode_linear(cs, x, w, y, rows, 1U, out_scale, need_barrier);
  }

  void encode_comp_pool_r2(ComputeStream &cs, id<MTLBuffer> c_kv,
                           NSUInteger kv_byte_off, id<MTLBuffer> c_sc,
                           NSUInteger sc_byte_off, const PlaneRef &comp_norm,
                           id<MTLBuffer> kv_state, id<MTLBuffer> sc_state,
                           id<MTLBuffer> latents_out, NSUInteger lat_byte_off,
                           std::uint32_t seq_len, std::uint32_t hd,
                           std::uint32_t ratio, std::uint32_t sp,
                           std::uint32_t new_latents) const {
    Dsv41CompressorPoolParamsHost cp{1U, seq_len, hd, ratio, sp, new_latents};
    if (!disable_indexer_v2 && !row_exact_mode && ratio == 2U &&
        seq_len >= 16U && (pso_comp_pool_r2_par != nil) &&
        (pso_comp_pool_r2_tail != nil)) {
      if (new_latents > 0U) {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:pso_comp_pool_r2_par];
        [enc setBuffer:c_kv offset:kv_byte_off atIndex:0];
        [enc setBuffer:c_sc offset:sc_byte_off atIndex:1];
        [enc setBuffer:kv_state offset:0 atIndex:2];
        [enc setBuffer:sc_state offset:0 atIndex:3];
        [enc setBuffer:latents_out offset:lat_byte_off atIndex:4];
        [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(hd, new_latents, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
      }
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:pso_comp_pool_r2_tail];
        [enc setBuffer:c_kv offset:kv_byte_off atIndex:0];
        [enc setBuffer:c_sc offset:sc_byte_off atIndex:1];
        [enc setBuffer:kv_state offset:0 atIndex:2];
        [enc setBuffer:sc_state offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(hd, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      return;
    }
    id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
    [enc setComputePipelineState:pso_comp_pool];
    [enc setBuffer:c_kv offset:kv_byte_off atIndex:0];
    [enc setBuffer:c_sc offset:sc_byte_off atIndex:1];
    set_plane(enc, comp_norm, 2);
    [enc setBuffer:kv_state offset:0 atIndex:3];
    [enc setBuffer:sc_state offset:0 atIndex:4];
    [enc setBuffer:latents_out offset:lat_byte_off atIndex:5];
    [enc setBytes:&cp length:sizeof(cp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((hd + 255U) / 256U, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_fp4_act_quant_dual(ComputeStream &cs, id<MTLBuffer> buf_f32,
                                 id<MTLBuffer> buf_f16,
                                 std::uint32_t total_elems,
                                 bool need_barrier = true,
                                 bool use_coal_bf16 = false) const {
    const std::uint32_t groups = total_elems / 32U;
    if (groups == 0U) return;
    id<MTLComputeCommandEncoder> enc = cs.next_compute(need_barrier);
    if (use_coal_bf16 && (pso_fp4_act_coal_bf16 != nil)) {
      [enc setComputePipelineState:pso_fp4_act_coal_bf16];
      [enc setBuffer:buf_f32 offset:0 atIndex:0];
      [enc setBuffer:buf_f16 offset:0 atIndex:1];
      [enc setBytes:&groups length:sizeof(groups) atIndex:2];
      const std::uint32_t threads = groups * 4U;
      [enc dispatchThreadgroups:MTLSizeMake((threads + 255U) / 256U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return;
    }
    [enc setComputePipelineState:pso_fp4_act_dual];
    [enc setBuffer:buf_f32 offset:0 atIndex:0];
    [enc setBuffer:buf_f16 offset:0 atIndex:1];
    [enc setBytes:&groups length:sizeof(groups) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((groups + 255U) / 256U, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encode_indexer_for_slot(ComputeStream &cs, std::int32_t layer_id,
                               id<MTLBuffer> k_cache_buf,
                               std::uint32_t row_off, std::uint32_t seq_len,
                               std::uint32_t sp, std::uint32_t ratio,
                               std::uint32_t total_compress_len,
                               std::uint32_t max_comp_len,
                               std::uint32_t comp_k,
                               bool use_idx_bf16_v2 = false) const {
    const std::uint32_t inh = static_cast<std::uint32_t>(cfg.index_n_heads);
    const std::uint32_t ihd = static_cast<std::uint32_t>(cfg.index_head_dim);
    const std::uint32_t cand_blk_sz =
        static_cast<std::uint32_t>(std::max(1, cfg.candidate_block_size));
    const std::uint32_t max_cand_blks =
        static_cast<std::uint32_t>(std::max(1, cfg.candidate_topk_blocks));
    const std::int32_t c_src_l = cfg.candidate_source_layer_id;
    const bool is_cand_src = (layer_id == c_src_l);
    const bool c_src_ratio_match =
        (c_src_l >= 0 &&
         static_cast<std::size_t>(c_src_l) < cfg.compress_ratios.size() &&
         static_cast<std::size_t>(layer_id) < cfg.compress_ratios.size() &&
         cfg.compress_ratios[static_cast<std::size_t>(c_src_l)] ==
             cfg.compress_ratios[static_cast<std::size_t>(layer_id)]);
    const bool use_idx_nax =
        is_apple10 && !disable_nax_indexer && !row_exact_mode &&
        (inh == 32U) && (ihd == 128U);
    const bool uses_cands =
        (c_src_l >= 0 && c_src_l < layer_id && c_src_ratio_match &&
         (use_idx_nax
              ? (ws_shared_cand_ids[static_cast<std::size_t>(c_src_l)] != nil &&
                 ws_shared_cand_cnt[static_cast<std::size_t>(c_src_l)] != nil)
              : (ws_shared_cands[static_cast<std::size_t>(c_src_l)] != nil)));
    const bool use_compact_cand =
        use_idx_nax && uses_cands &&
        (total_compress_len > max_cand_blks * cand_blk_sz);
    const std::uint32_t score_cols =
        use_compact_cand ? (max_cand_blks * cand_blk_sz) : total_compress_len;
    const std::uint64_t cap_cells =
        std::max<std::uint64_t>(1ULL, ws_idx_score_cells);
    std::uint32_t strip_cap = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1ULL, cap_cells / std::max<std::uint32_t>(1U, score_cols)));
    if (strip_cap >= 4U) {
      strip_cap = (strip_cap / 4U) * 4U;
    }
    strip_cap = std::min(strip_cap, seq_len);

    id<MTLBuffer> cand_mask_buf =
        (c_src_l >= 0 && ws_shared_cands[static_cast<std::size_t>(c_src_l)] != nil)
            ? ws_shared_cands[static_cast<std::size_t>(c_src_l)]
            : ws_dummy_norm;
    id<MTLBuffer> cand_ids_buf =
        (c_src_l >= 0 && ws_shared_cand_ids[static_cast<std::size_t>(c_src_l)] != nil)
            ? ws_shared_cand_ids[static_cast<std::size_t>(c_src_l)]
            : ws_dummy_opt;
    id<MTLBuffer> cand_cnt_buf =
        (c_src_l >= 0 && ws_shared_cand_cnt[static_cast<std::size_t>(c_src_l)] != nil)
            ? ws_shared_cand_cnt[static_cast<std::size_t>(c_src_l)]
            : ws_dummy_opt;

    for (std::uint32_t s0 = 0U; s0 < seq_len; s0 += strip_cap) {
      const std::uint32_t s_len = std::min(strip_cap, seq_len - s0);
      const std::uint32_t sp_s = sp + s0;
      const NSUInteger iq_f32_off =
          static_cast<NSUInteger>(row_off + s0) * inh * ihd * sizeof(float);
      const NSUInteger iq_f16_off =
          static_cast<NSUInteger>(row_off + s0) * inh * ihd * sizeof(std::uint16_t);
      const NSUInteger iw_off =
          static_cast<NSUInteger>(row_off + s0) * inh * sizeof(float);
      const NSUInteger topk_row_stride =
          static_cast<NSUInteger>(std::max(1, cfg.index_topk));
      const NSUInteger st_off =
          static_cast<NSUInteger>(row_off + s0) * topk_row_stride * sizeof(std::int32_t);
      const NSUInteger cand_mask_off =
          static_cast<NSUInteger>(row_off + s0) * max_comp_len;
      const NSUInteger cand_ids_off =
          static_cast<NSUInteger>(row_off + s0) * max_cand_blks * sizeof(std::uint32_t);
      const NSUInteger cand_cnt_off =
          static_cast<NSUInteger>(row_off + s0) * sizeof(std::uint32_t);

      if (use_idx_nax) {
        Dsv41IndexerScoreNaxParamsHost sp_h{
            1U,
            s_len,
            total_compress_len,
            score_cols,
            inh,
            ihd,
            sp_s,
            ratio,
            max_comp_len,
            use_compact_cand ? 1U : 0U,
            max_cand_blks,
            cand_blk_sz,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        if (use_compact_cand || s_len == 1U) {
          [enc setComputePipelineState:(use_idx_bf16_v2 && pso_idx_score_nax_bf16_cand != nil)
                                           ? pso_idx_score_nax_bf16_cand
                                           : pso_idx_score_nax_cand];
          [enc setBuffer:ws_idx_q_f16 offset:iq_f16_off atIndex:0];
          [enc setBuffer:k_cache_buf offset:0 atIndex:1];
          [enc setBuffer:ws_idx_w offset:iw_off atIndex:2];
          [enc setBuffer:use_compact_cand ? cand_ids_buf : ws_dummy_opt
                  offset:use_compact_cand ? cand_ids_off : 0
                 atIndex:3];
          [enc setBuffer:use_compact_cand ? cand_cnt_buf : ws_dummy_opt
                  offset:use_compact_cand ? cand_cnt_off : 0
                 atIndex:4];
          [enc setBuffer:ws_idx_scores offset:0 atIndex:5];
          [enc setBytes:&sp_h length:sizeof(sp_h) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((score_cols + 255U) / 256U, s_len, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:(use_idx_bf16_v2 && pso_idx_score_nax_bf16_bt2 != nil)
                                           ? pso_idx_score_nax_bf16_bt2
                                           : pso_idx_score_nax_bt2];
          [enc setBuffer:ws_idx_q_f16 offset:iq_f16_off atIndex:0];
          [enc setBuffer:k_cache_buf offset:0 atIndex:1];
          [enc setBuffer:ws_idx_w offset:iw_off atIndex:2];
          [enc setBuffer:ws_idx_scores offset:0 atIndex:3];
          [enc setBytes:&sp_h length:sizeof(sp_h) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((score_cols + 255U) / 256U,
                                                (s_len + 1U) / 2U, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      } else {
        Dsv41IndexerScoreParamsHost sp_h{
            1U,
            s_len,
            total_compress_len,
            inh,
            ihd,
            sp_s,
            ratio,
            max_comp_len,
            total_compress_len,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:pso_idx_score];
        [enc setBuffer:ws_idx_q offset:iq_f32_off atIndex:0];
        [enc setBuffer:k_cache_buf offset:0 atIndex:1];
        [enc setBuffer:ws_idx_w offset:iw_off atIndex:2];
        [enc setBuffer:ws_idx_scores offset:0 atIndex:3];
        [enc setBytes:&sp_h length:sizeof(sp_h) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((total_compress_len + 3U) / 4U,
                                              s_len, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      if (is_cand_src) {
        Dsv41IndexerCandParamsHost cp_h{
            1U,
            s_len,
            total_compress_len,
            ratio,
            sp_s,
            max_cand_blks,
            cand_blk_sz,
            use_idx_nax ? total_compress_len : max_comp_len,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        if (use_idx_nax) {
          const bool use_r2048 = !disable_indexer_v2 && !row_exact_mode &&
                                 seq_len >= 16U && (pso_idx_cand_r2048 != nil);
          [enc setComputePipelineState:use_r2048 ? pso_idx_cand_r2048
                                                 : pso_idx_cand_r256];
          [enc setBuffer:ws_idx_scores offset:0 atIndex:0];
          [enc setBuffer:cand_ids_buf offset:cand_ids_off atIndex:1];
          [enc setBuffer:cand_cnt_buf offset:cand_cnt_off atIndex:2];
          [enc setBytes:&cp_h length:sizeof(cp_h) atIndex:3];
        } else {
          [enc setComputePipelineState:pso_idx_cand];
          [enc setBuffer:ws_idx_scores offset:0 atIndex:0];
          [enc setBuffer:cand_mask_buf offset:cand_mask_off atIndex:1];
          [enc setBytes:&cp_h length:sizeof(cp_h) atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(s_len, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      {
        Dsv41IndexerTopkParamsHost tp_h{
            s_len,
            total_compress_len,
            score_cols,
            comp_k,
            ratio,
            sp_s,
            s_len,
            (!use_idx_nax && uses_cands) ? 1U : 0U,
            max_comp_len,
            use_compact_cand ? 1U : 0U,
            max_cand_blks,
            cand_blk_sz,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        if (use_idx_nax) {
          const bool use_r2048 = !disable_indexer_v2 && !row_exact_mode &&
                                 seq_len >= 16U && (pso_idx_topk_r2048 != nil);
          if (use_r2048) {
            [enc setComputePipelineState:pso_idx_topk_r2048];
            [enc setBuffer:ws_idx_scores offset:0 atIndex:0];
            [enc setBuffer:use_compact_cand ? cand_ids_buf : ws_dummy_opt
                    offset:use_compact_cand ? cand_ids_off : 0
                   atIndex:1];
            [enc setBuffer:use_compact_cand ? cand_cnt_buf : ws_dummy_opt
                    offset:use_compact_cand ? cand_cnt_off : 0
                   atIndex:2];
            [enc setBuffer:ws_shared_topk[static_cast<std::size_t>(layer_id)]
                    offset:st_off
                   atIndex:3];
            [enc setBytes:&tp_h length:sizeof(tp_h) atIndex:4];
          } else {
            [enc setComputePipelineState:pso_idx_topk_r256];
            [enc setBuffer:ws_idx_scores offset:0 atIndex:0];
            [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
            [enc setBuffer:use_compact_cand ? cand_ids_buf : ws_dummy_opt
                    offset:use_compact_cand ? cand_ids_off : 0
                   atIndex:2];
            [enc setBuffer:use_compact_cand ? cand_cnt_buf : ws_dummy_opt
                    offset:use_compact_cand ? cand_cnt_off : 0
                   atIndex:3];
            [enc setBuffer:ws_shared_topk[static_cast<std::size_t>(layer_id)]
                    offset:st_off
                   atIndex:4];
            [enc setBytes:&tp_h length:sizeof(tp_h) atIndex:5];
          }
        } else {
          [enc setComputePipelineState:pso_idx_topk];
          [enc setBuffer:ws_idx_scores offset:0 atIndex:0];
          [enc setBuffer:uses_cands ? cand_mask_buf : ws_dummy_norm
                  offset:uses_cands ? cand_mask_off : 0
                 atIndex:1];
          [enc setBuffer:ws_shared_topk[static_cast<std::size_t>(layer_id)]
                  offset:st_off
                 atIndex:2];
          [enc setBytes:&tp_h length:sizeof(tp_h) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(s_len, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }
  }

  // Encode Attention + KV Ring + Compressor + Indexer + Sparse Attn + o_proj
  // Works for single-slot [bsz=1, seq_len] OR per-slot slice in a batch!
  void encode_block_attention(ComputeStream &cs, std::int32_t layer_id,
                              const BlockRefs &blk, std::uint32_t total_rows,
                              std::span<SlotState *const> batch_slots,
                              std::span<const std::int32_t> slot_start_pos,
                              std::uint32_t seq_len,
                              const DeferredHcPre *deferred_hc = nullptr) {
    const std::uint32_t n_heads = static_cast<std::uint32_t>(cfg.num_attention_heads);
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t rd = static_cast<std::uint32_t>(cfg.qk_rope_head_dim);
    const std::uint32_t q_lora = static_cast<std::uint32_t>(cfg.q_lora_rank);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const std::int32_t ratio =
        (layer_id < static_cast<std::int32_t>(cfg.compress_ratios.size()))
            ? cfg.compress_ratios[static_cast<std::size_t>(layer_id)]
            : 0;
    const bool use_yarn = (ratio > 0);
    const std::uint32_t nhd = n_heads * hd;

    const bool can_overlap_attn =
        cs.concurrent && (total_rows <= 8U) && (batch_slots.size() == 1U);
    if (can_overlap_attn) {
      SlotState *sl = batch_slots[0];
      const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[0]);
      const float eps = static_cast<float>(cfg.rms_norm_eps);
      const std::uint32_t inh = static_cast<std::uint32_t>(cfg.index_n_heads);
      const std::uint32_t ihd = static_cast<std::uint32_t>(cfg.index_head_dim);
      const bool has_comp = (ratio > 0 && blk.has_compressor);
      const bool has_idx = (ratio > 0 && blk.has_indexer);

      std::uint32_t total_compress_len = 0U;
      std::uint32_t new_latents = 0U;
      std::uint32_t prev_compress_len = 0U;
      std::uint32_t max_comp_len = 1U;
      std::uint32_t comp_k = 0U;
      if (ratio > 0) {
        total_compress_len = (sp + seq_len) / static_cast<std::uint32_t>(ratio);
        prev_compress_len = sp / static_cast<std::uint32_t>(ratio);
        new_latents = total_compress_len - prev_compress_len;
        max_comp_len = max_context / static_cast<std::uint32_t>(ratio);
      }
      const std::uint32_t cand_limit =
          static_cast<std::uint32_t>(std::max(1, cfg.candidate_topk_blocks)) *
          static_cast<std::uint32_t>(std::max(1, cfg.candidate_block_size));
      const bool skip_idx_empty =
          !disable_mla_csa2_v5 && !row_exact_mode && has_idx &&
          (total_compress_len == 0U);
      const bool trivial_idx_topk =
          !disable_mla_csa2_v5 && !row_exact_mode && has_idx &&
          (total_compress_len > 0U) &&
          (total_compress_len <= static_cast<std::uint32_t>(cfg.index_topk)) &&
          (total_compress_len <= cand_limit) &&
          (pso_idx_topk_r256 != nil);
      const bool skip_idx_q_path = skip_idx_empty || trivial_idx_topk;
      if (trivial_idx_topk) {
        comp_k = total_compress_len;
      }

      cs.switch_bucket("mla_proj");
      // Stage 2: flush ws_x_norm once, then overlap disjoint projections + deferred hc_mix
      std::uint32_t wqa_sk = 1U;
      std::uint32_t wkv_sk = 1U;
      const bool use_ov_q8_nax = !disable_smallm_nax && !disable_fast_linear &&
                                 total_rows >= 2U && total_rows <= 8U &&
                                 blk.wq_a.is_q8() && blk.wkv.is_q8() &&
                                 (blk.wq_a.cols >= 64) &&
                                 ((blk.wq_a.cols & 63) == 0) &&
                                 (blk.wkv.cols >= 64) &&
                                 ((blk.wkv.cols & 63) == 0);
      std::uint32_t wqa_div_s = 1U, wkv_div_s = 1U;
      const bool use_ov_q8_v5_multi =
          blk.wq_a.is_q8() && blk.wkv.is_q8() &&
          pick_q8_v5_multi(total_rows, static_cast<std::uint32_t>(blk.wq_a.rows), 1U,
                           static_cast<std::uint32_t>(blk.wq_a.cols),
                           static_cast<std::uint32_t>(blk.wq_a.padded_k > 0 ? blk.wq_a.padded_k : align_up64(blk.wq_a.cols, 64ULL)),
                           wqa_div_s) != nil &&
          pick_q8_v5_multi(total_rows, static_cast<std::uint32_t>(blk.wkv.rows), 1U,
                           static_cast<std::uint32_t>(blk.wkv.cols),
                           static_cast<std::uint32_t>(blk.wkv.padded_k > 0 ? blk.wkv.padded_k : align_up64(blk.wkv.cols, 64ULL)),
                           wkv_div_s) != nil;
      if (use_ov_q8_v5_multi) {
        encode_linear(cs, ws_x_norm, blk.wq_a, ws_qa, total_rows, 1U, 1.0F, true);
        encode_linear(cs, ws_x_norm, blk.wkv, ws_kva, total_rows, 1U, 1.0F, false);
      } else if (use_ov_q8_nax) {
        wqa_sk = encode_q8_smallm_nax_part(cs, ws_x_norm, blk.wq_a, ws_qa, 0U,
                                           total_rows, 1U, true, true);
        wkv_sk = encode_q8_smallm_nax_part(cs, ws_x_norm, blk.wkv, ws_kva,
                                           kSplitKSliceBudgetBytes, total_rows,
                                           1U, true, false);
      } else {
        encode_linear(cs, ws_x_norm, blk.wq_a, ws_qa, total_rows, 1U, 1.0F,
                      true);
        encode_linear(cs, ws_x_norm, blk.wkv, ws_kva, total_rows, 1U, 1.0F,
                      blk.wkv.is_mivfp4());
      }
      if (has_comp) {
        encode_linear(cs, ws_x_norm, blk.comp_wkv, ws_c_kv, total_rows, 1U, 1.0F,
                      blk.comp_wkv.is_mivfp4());
        if (ratio > 1) {
          encode_linear(cs, ws_x_norm, blk.comp_wgate, ws_c_sc, total_rows, 1U,
                        1.0F, blk.comp_wgate.is_mivfp4());
        }
      }
      if (has_idx && !skip_idx_q_path) {
        const float w_scale = 1.0F / (std::sqrt(static_cast<float>(ihd)) *
                                      std::sqrt(static_cast<float>(inh)));
        encode_linear(cs, ws_x_norm, blk.idx_weights_proj, ws_idx_w, total_rows,
                      1U, w_scale, blk.idx_weights_proj.is_mivfp4());
      }
      if (deferred_hc != nullptr) {
        encode_hc_mix_only(
            cs, *static_cast<const MatWeightRef *>(deferred_hc->fn), total_rows,
            false);
      }

      // Stage 2b: overlapped deterministic Split-K reductions for wq_a & wkv
      if (wqa_sk > 1U || wkv_sk > 1U) {
        bool bar = true;
        if (wqa_sk > 1U) {
          encode_splitk_reduce(cs, ws_splitk_part, 0U, ws_qa,
                               total_rows * static_cast<std::uint32_t>(blk.wq_a.rows),
                               wqa_sk, bar);
          bar = false;
        }
        if (wkv_sk > 1U) {
          encode_splitk_reduce(cs, ws_splitk_part, kSplitKSliceBudgetBytes,
                               ws_kva,
                               total_rows * static_cast<std::uint32_t>(blk.wkv.rows),
                               wkv_sk, bar);
        }
      }

      // Stage 3: disjoint norms + fused kv_norm_rope + trivial_idx_topk + compressor pool + verify snapshots
      encode_rmsnorm(cs, ws_qa, blk.q_norm, ws_qr, total_rows, q_lora, eps, true);
      const bool use_kv_norm_rope =
          !disable_mla_csa2_v5 && !row_exact_mode && (rd > 0U) &&
          ((rd & 1U) == 0U) && (rd <= hd) && (pso_rmsnorm_rope != nil);
      if (use_kv_norm_rope) {
        Dsv41RmsNormRopeParamsHost krp{total_rows, hd, rd, sp, eps, 0U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_rmsnorm_rope];
        [enc setBuffer:ws_kva offset:0 atIndex:0];
        set_plane(enc, blk.kv_norm.p0, 1);
        [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                offset:0
               atIndex:2];
        [enc setBuffer:ws_kv_chunk offset:0 atIndex:3];
        [enc setBytes:&krp length:sizeof(krp) atIndex:4];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(total_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        encode_rmsnorm(cs, ws_kva, blk.kv_norm, ws_kv_chunk, total_rows, hd, eps,
                       false);
      }
      if (trivial_idx_topk) {
        Dsv41IndexerTopkParamsHost tp_h{
            seq_len,
            total_compress_len,
            total_compress_len,
            comp_k,
            static_cast<std::uint32_t>(ratio),
            sp,
            seq_len,
            0U,
            total_compress_len,
            0U,
            static_cast<std::uint32_t>(std::max(1, cfg.candidate_topk_blocks)),
            static_cast<std::uint32_t>(std::max(1, cfg.candidate_block_size)),
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_idx_topk_r256];
        [enc setBuffer:ws_idx_scores offset:0 atIndex:0];
        [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:2];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
        [enc setBuffer:ws_shared_topk[static_cast<std::size_t>(layer_id)]
                offset:0
               atIndex:4];
        [enc setBytes:&tp_h length:sizeof(tp_h) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      if (deferred_hc != nullptr) {
        encode_hc_sinkhorn_only(
            cs, *static_cast<const MatWeightRef *>(deferred_hc->scale),
            *static_cast<const MatWeightRef *>(deferred_hc->base), total_rows,
            false);
      }
      if (has_comp) {
        if (ratio == 1) {
          Dsv41RmsNormParamsHost rnp{seq_len, hd, 0U, eps};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_rmsnorm];
          [enc setBuffer:ws_c_kv offset:0 atIndex:0];
          set_plane(enc, blk.comp_norm.p0, 1);
          [enc setBuffer:ws_latents offset:0 atIndex:2];
          [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
          [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          if (static_cast<std::size_t>(layer_id) < ws_comp_verify_kv.size() &&
              ws_comp_verify_kv[static_cast<std::size_t>(layer_id)] != nil) {
            encode_copy_f32(
                cs, ws_c_kv, 0,
                ws_comp_verify_kv[static_cast<std::size_t>(layer_id)], 0,
                seq_len * hd, false);
            encode_copy_f32(
                cs, ws_c_sc, 0,
                ws_comp_verify_sc[static_cast<std::size_t>(layer_id)], 0,
                seq_len * hd, false);
          }
          Dsv41CompressorPoolParamsHost cp{
              1U, seq_len, hd, static_cast<std::uint32_t>(ratio), sp, new_latents};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_comp_pool];
          [enc setBuffer:ws_c_kv offset:0 atIndex:0];
          [enc setBuffer:ws_c_sc offset:0 atIndex:1];
          set_plane(enc, blk.comp_norm.p0, 2);
          [enc setBuffer:sl->comp_kv_state[static_cast<std::size_t>(layer_id)]
                 offset:0
                atIndex:3];
          [enc setBuffer:sl->comp_sc_state[static_cast<std::size_t>(layer_id)]
                 offset:0
                atIndex:4];
          [enc setBuffer:ws_comp_pool_tmp offset:0 atIndex:5];
          [enc setBytes:&cp length:sizeof(cp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((hd + 255U) / 256U, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }

      // Stage 4: wq_b (inline fwht64 + optional inline Q-RoPE) + kv_chunk RoPE + comp_norm + idx_wq_b
      const std::uint32_t wqb_k_pad = static_cast<std::uint32_t>(
          blk.wq_b.padded_k > 0 ? blk.wq_b.padded_k : align_up64(blk.wq_b.cols, 64ULL));
      const bool use_wqb_v5 =
          (total_rows == 1U) && blk.wq_b.is_mivfp4() && !disable_gemv_v5 &&
          !disable_fast_linear && !row_exact_mode && ((wqb_k_pad & 63U) == 0U) &&
          (pso_mivfp4_gemv_v5_coal8_fwht != nil);
      const bool use_wqb_v5_rope =
          use_wqb_v5 && !disable_mla_csa2_v5 && (hd >= 8U) && ((hd & 7U) == 0U) &&
          (rd > 0U) && ((rd & 1U) == 0U) && (rd <= hd) &&
          (pso_mivfp4_gemv_v5_coal8_fwht_rope != nil);
      if (use_wqb_v5_rope) {
        const std::uint32_t n_wqb = static_cast<std::uint32_t>(blk.wq_b.rows);
        const std::uint32_t k_wqb = static_cast<std::uint32_t>(blk.wq_b.cols);
        const std::uint32_t bn_wqb = (n_wqb >= 65536U) ? 32U : 16U;
        const std::uint32_t pn_wqb = align_up(n_wqb, bn_wqb);
        Dsv41Mivfp4RopeParamsHost rp{n_wqb, k_wqb, wqb_k_pad, bn_wqb, pn_wqb, hd, rd, sp};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:pso_mivfp4_gemv_v5_coal8_fwht_rope];
        [enc setBuffer:ws_qr offset:0 atIndex:0];
        set_plane(enc, blk.wq_b.p0, 1);
        set_plane(enc, blk.wq_b.p1, 2);
        [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                offset:0
               atIndex:3];
        [enc setBuffer:ws_q offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_wqb + 7U) / 8U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else if (use_wqb_v5) {
        encode_linear(cs, ws_qr, blk.wq_b, ws_q, 1U, 1U, 1.0F, true);
      } else if (blk.wq_b.is_mivfp4()) {
        encode_linear_fwht64_only(cs, ws_qr, blk.wq_b, ws_rot_buf, total_rows,
                                  true);
      } else {
        encode_linear(cs, ws_qr, blk.wq_b, ws_q, total_rows, 1U, 1.0F, true);
      }
      if (!use_kv_norm_rope) {
        encode_rope(cs, ws_kv_chunk, use_yarn, 1U, seq_len, 1U, hd, sp, false,
                    nil, 0, false);
      }
      if (has_comp && ratio > 1 && new_latents > 0U) {
        Dsv41RmsNormParamsHost rnp{new_latents, hd, 0U, eps};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:ws_comp_pool_tmp offset:0 atIndex:0];
        set_plane(enc, blk.comp_norm.p0, 1);
        [enc setBuffer:ws_latents offset:0 atIndex:2];
        [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
        [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(new_latents, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      std::uint32_t idx_wqb_sk = 1U;
      bool idx_wqb_deferred_reduce = false;
      bool idx_wqb_deferred_rope = false;
      if (has_idx && !skip_idx_q_path) {
        if (blk.idx_wq_b.is_mivfp4()) {
          encode_linear_fwht64_only(cs, ws_qr, blk.idx_wq_b, ws_shared_rot_buf,
                                    total_rows, false);
          idx_wqb_deferred_rope = true;
        } else if (!disable_smallm_nax && !disable_fast_linear &&
                   total_rows >= 2U && total_rows <= 8U &&
                   blk.idx_wq_b.is_q8() && (blk.idx_wq_b.cols >= 64) &&
                   ((blk.idx_wq_b.cols & 63) == 0)) {
          // Use disjoint slice kSplitKSliceBudgetBytes so idx_wq_b never collides with wq_b (slice 0)
          idx_wqb_sk = encode_q8_smallm_nax_part(
              cs, ws_qr, blk.idx_wq_b, ws_idx_q, kSplitKSliceBudgetBytes,
              total_rows, 1U, true, false);
          idx_wqb_deferred_reduce = (idx_wqb_sk > 1U);
          idx_wqb_deferred_rope = idx_wqb_deferred_reduce;
        } else {
          encode_linear(cs, ws_qr, blk.idx_wq_b, ws_idx_q, total_rows, 1U, 1.0F,
                        false);
        }
      }

      // Stage 5: wq_b GEMV (slice 0) || idx_wq_b reduce (slice 8 MiB) / GEMV + idx_wk proj
      bool s5_bar = true;
      std::uint32_t wqb_sk = 1U;
      if (blk.wq_b.is_mivfp4() && !use_wqb_v5) {
        encode_linear_mivfp4_post_fwht(cs, ws_rot_buf, blk.wq_b, ws_q,
                                       total_rows, s5_bar, true, true, &wqb_sk);
        s5_bar = false;
      }
      if (has_idx) {
        if (!skip_idx_q_path) {
          if (blk.idx_wq_b.is_mivfp4()) {
            encode_linear_mivfp4_post_fwht(cs, ws_shared_rot_buf, blk.idx_wq_b,
                                           ws_idx_q, total_rows, s5_bar, false);
            s5_bar = false;
          } else if (idx_wqb_deferred_reduce) {
            encode_splitk_reduce(
                cs, ws_splitk_part, kSplitKSliceBudgetBytes, ws_idx_q,
                total_rows * static_cast<std::uint32_t>(blk.idx_wq_b.rows),
                idx_wqb_sk, s5_bar);
            s5_bar = false;
          } else {
            encode_rope(cs, ws_idx_q, use_yarn, 1U, seq_len, inh, ihd, sp, false,
                        nil, 0, s5_bar);
            s5_bar = false;
          }
        }
        if (total_compress_len > 0U && blk.has_indexer_k && new_latents > 0U) {
          Dsv41DirectLinearParamsHost dlp{new_latents, ihd, hd,
                                          blk.idx_wk.is_f32() ? 1U : 0U, 1.0F};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(s5_bar);
          s5_bar = false;
          [enc setComputePipelineState:pso_direct_linear];
          [enc setBuffer:ws_latents offset:0 atIndex:0];
          set_plane(enc, blk.idx_wk.p0, 1);
          [enc setBuffer:ws_qa offset:0 atIndex:2];
          [enc setBytes:&dlp length:sizeof(dlp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((ihd + 3U) / 4U, new_latents, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      }
      if (wqb_sk > 1U) {
        encode_splitk_reduce(
            cs, ws_splitk_part, 0U, ws_q,
            total_rows * static_cast<std::uint32_t>(blk.wq_b.rows), wqb_sk,
            true);
      }

      // Stage 6: Q RoPE + idx_q quant/RoPE + idx_k_norm (strict s6_bar discipline)
      bool s6_bar = true;
      if (!use_wqb_v5_rope) {
        encode_rope(cs, ws_q, use_yarn, 1U, seq_len, n_heads, hd, sp, false,
                    nil, 0, s6_bar);
        s6_bar = false;
      }
      if (has_idx) {
        if (!skip_idx_q_path) {
          if (idx_wqb_deferred_rope) {
            encode_rope(cs, ws_idx_q, use_yarn, 1U, seq_len, inh, ihd, sp, false,
                        nil, 0, s6_bar);
          } else {
            encode_fp4_act_quant_dual(cs, ws_idx_q, ws_idx_q_f16,
                                      total_rows * inh * ihd, s6_bar);
          }
          s6_bar = false;
        }
        if (total_compress_len > 0U && blk.has_indexer_k && new_latents > 0U) {
          Dsv41RmsNormParamsHost rnp{new_latents, ihd, 0U, eps};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(s6_bar);
          s6_bar = false;
          [enc setComputePipelineState:pso_rmsnorm];
          [enc setBuffer:ws_qa offset:0 atIndex:0];
          set_plane(enc, blk.idx_k_norm.p0, 1);
          [enc setBuffer:ws_idx_k offset:0 atIndex:2];
          [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
          [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(new_latents, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }

      cs.switch_bucket("indexer");
      const std::int32_t kv_own =
          kv_owner_layer[static_cast<std::size_t>(layer_id)];
      const std::int32_t idx_own =
          index_owner_layer[static_cast<std::size_t>(layer_id)];
      bool idx_ran_any_before_comp = false;
      if (has_idx && !skip_idx_q_path && idx_wqb_deferred_rope) {
        encode_fp4_act_quant_dual(cs, ws_idx_q, ws_idx_q_f16,
                                  total_rows * inh * ihd, true);
        idx_ran_any_before_comp = true;
      }
      if (ratio > 0) {
        if (has_idx && total_compress_len > 0U) {
          comp_k = static_cast<std::uint32_t>(
              std::min<std::uint32_t>(cfg.index_topk, total_compress_len));
          if (blk.has_indexer_k && new_latents > 0U) {
            std::vector<std::int32_t> kpos(new_latents);
            for (std::uint32_t j = 0; j < new_latents; ++j) {
              kpos[j] = static_cast<std::int32_t>(
                  (prev_compress_len + j) * static_cast<std::uint32_t>(ratio));
            }
            const NSUInteger kpos_off = append_pos_slice(kpos);
            encode_rope(cs, ws_idx_k, true, 1U, new_latents, 1U, ihd, 0U, false,
                        ws_pos_buf, kpos_off, true);
            encode_fp4_act_quant(cs, ws_idx_k, new_latents * ihd, true);
            {
              Dsv41IndexerKStoreParamsHost ikp{
                  1U, new_latents, ihd, prev_compress_len, max_comp_len};
              const std::uint32_t tot = new_latents * ihd;
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_idx_k_store];
              [enc setBuffer:ws_idx_k offset:0 atIndex:0];
              [enc setBuffer:sl->index_k_cache[static_cast<std::size_t>(layer_id)]
                     offset:0
                    atIndex:1];
              [enc setBytes:&ikp length:sizeof(ikp) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            idx_ran_any_before_comp = true;
          }
          if (!trivial_idx_topk) {
            id<MTLBuffer> k_cache_buf =
                (kv_own >= 0 &&
                 sl->index_k_cache[static_cast<std::size_t>(kv_own)] != nil)
                    ? sl->index_k_cache[static_cast<std::size_t>(kv_own)]
                    : ws_dummy_norm;
            encode_indexer_for_slot(cs, layer_id, k_cache_buf, 0U, seq_len, sp,
                                    static_cast<std::uint32_t>(ratio),
                                    total_compress_len, max_comp_len, comp_k);
            idx_ran_any_before_comp = true;
          }
        } else if (idx_own >= 0 && total_compress_len > 0U) {
          comp_k = static_cast<std::uint32_t>(
              std::min<std::uint32_t>(cfg.index_topk, total_compress_len));
        }

        if (has_comp && new_latents > 0U) {
          std::vector<std::int32_t> kpos(new_latents);
          for (std::uint32_t j = 0; j < new_latents; ++j) {
            kpos[j] = static_cast<std::int32_t>((prev_compress_len + j) *
                                                static_cast<std::uint32_t>(ratio));
          }
          const NSUInteger kpos_off = append_pos_slice(kpos);
          encode_rope(cs, ws_latents, true, 1U, new_latents, 1U, hd, 0U, false,
                      ws_pos_buf, kpos_off, !idx_ran_any_before_comp);
          {
            Dsv41CompressKvStoreParamsHost ckp{
                1U,
                new_latents,
                hd,
                prev_compress_len,
                max_comp_len,
                use_fp4_compress_kv ? 1U : 0U,
                compress_record_bytes,
            };
            const std::uint32_t tot =
                use_fp4_compress_kv ? (new_latents * (hd / 16U))
                                    : (new_latents * hd);
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_comp_kv_store];
            [enc setBuffer:ws_latents offset:0 atIndex:0];
            [enc setBuffer:sl->compress_kv_cache[static_cast<std::size_t>(layer_id)]
                   offset:0
                  atIndex:1];
            [enc setBytes:&ckp length:sizeof(ckp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
      }

      cs.switch_bucket("csa2_attn");
      id<MTLBuffer> comp_buf =
          (kv_own >= 0 &&
           sl->compress_kv_cache[static_cast<std::size_t>(kv_own)] != nil)
              ? sl->compress_kv_cache[static_cast<std::size_t>(kv_own)]
              : ws_dummy_norm;
      id<MTLBuffer> topk_buf =
          (idx_own >= 0 && comp_k > 0U &&
           ws_shared_topk[static_cast<std::size_t>(idx_own)] != nil)
              ? ws_shared_topk[static_cast<std::size_t>(idx_own)]
              : ws_dummy_opt;
      const std::uint32_t eff_keys =
          std::min<std::uint32_t>(sp + seq_len, win) + comp_k;
      const bool use_fast_csa2 =
          !disable_fast_csa2 && !row_exact_mode && hd == 512U && rd <= 128U;
      const bool use_split_kv =
          (eff_keys >= 64U || options.path_overrides.contains("force_csa2_splitkv"));
      const std::uint32_t win_floor =
          (layer_id >= ced_mid_layer()) ? sl->decoder_win_valid_from : 0U;
      if (use_split_kv) {
        const bool use_mqa = use_fast_csa2 && ((n_heads & 3U) == 0U);
        const bool use_mqa_v5 =
            use_mqa && !disable_mla_csa2_v5 && (pso_csa2_mqa_reduce_v5_128t != nil);
        const std::uint32_t num_splits =
            use_mqa_v5
                ? std::max<std::uint32_t>(
                      1U, std::min<std::uint32_t>(eff_keys,
                                                   (eff_keys >= 256U) ? 32U : 16U))
                : (use_mqa ? ((eff_keys >= 256U) ? 16U : 8U)
                           : ((eff_keys >= 512U) ? 16U : ((eff_keys >= 128U) ? 8U : 4U)));
        Dsv41Csa2SplitKvParamsHost skp{
            .bsz = 1U,
            .seq_len = seq_len,
            .heads = n_heads,
            .head_dim = hd,
            .rope_dim = rd,
            .win_size = win,
            .start_pos = sp,
            .comp_k = comp_k,
            .max_compress_len = max_comp_len,
            .is_fp4 = use_fp4_compress_kv ? 1U : 0U,
            .record_bytes = compress_record_bytes,
            .disable_sink = 0U,
            .inverse_rope = 1U,
            .num_splits = num_splits,
            .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
            .win_floor_pos = win_floor,
        };
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
          [enc setComputePipelineState:use_mqa ? pso_csa2_mqa_splitkv : pso_csa2_splitkv];
          [enc setBuffer:ws_q offset:0 atIndex:0];
          [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
                 offset:0
                atIndex:1];
          [enc setBuffer:comp_buf offset:0 atIndex:2];
          [enc setBuffer:topk_buf offset:0 atIndex:3];
          [enc setBuffer:ws_kv_chunk offset:0 atIndex:4];
          [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:5];
          [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:6];
          [enc setBytes:&skp length:sizeof(skp) atIndex:7];
          if (use_mqa) {
            [enc dispatchThreadgroups:MTLSizeMake(seq_len * (n_heads >> 2U), num_splits, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, num_splits, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        }
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
          [enc setComputePipelineState:use_mqa_v5
                                           ? pso_csa2_mqa_reduce_v5_128t
                                           : (use_mqa ? pso_csa2_mqa_reduce
                                                      : pso_csa2_reduce)];
          [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:0];
          [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:1];
          set_plane(enc, blk.attn_sink.p0, 2);
          [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                 offset:0
                atIndex:3];
          [enc setBuffer:ws_attn_out offset:0 atIndex:4];
          [enc setBytes:&skp length:sizeof(skp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(use_mqa_v5 ? 128 : 32, 1, 1)];
        }
      } else {
        Dsv41Csa2AttnParamsHost ap{
            .bsz = 1U,
            .seq_len = seq_len,
            .heads = n_heads,
            .head_dim = hd,
            .rope_dim = rd,
            .win_size = win,
            .start_pos = sp,
            .comp_k = comp_k,
            .max_compress_len = max_comp_len,
            .is_fp4 = use_fp4_compress_kv ? 1U : 0U,
            .record_bytes = compress_record_bytes,
            .disable_sink = 0U,
            .inverse_rope = 1U,
            .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
            .win_floor_pos = win_floor,
        };
        const bool use_sp_v5 =
            use_fast_csa2 && !disable_mla_csa2_v5 && ((n_heads & 3U) == 0U) &&
            (pso_csa2_mqa_singlepass_v5 != nil);
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:use_sp_v5
                                         ? pso_csa2_mqa_singlepass_v5
                                         : (use_fast_csa2 ? pso_csa2_reg_attn
                                                          : pso_csa2_attn)];
        [enc setBuffer:ws_q offset:0 atIndex:0];
        [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
               offset:0
              atIndex:1];
        [enc setBuffer:comp_buf offset:0 atIndex:2];
        set_plane(enc, blk.attn_sink.p0, 3);
        [enc setBuffer:topk_buf offset:0 atIndex:4];
        [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
               offset:0
              atIndex:5];
        [enc setBuffer:ws_attn_out offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc setBuffer:ws_kv_chunk offset:0 atIndex:8];
        if (use_sp_v5) {
          [enc dispatchThreadgroups:MTLSizeMake(seq_len * (n_heads >> 2U), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
      }
      {
        const std::uint32_t n_write = std::min(seq_len, win);
        const std::uint32_t t_begin = seq_len - n_write;
        Dsv41WindowKvWriteParamsHost wp{1U, n_write, hd, win, sp + t_begin, hd};
        const std::uint32_t tot = n_write * hd;
        id<MTLComputeCommandEncoder> enc = cs.next_compute(!use_split_kv);
        [enc setComputePipelineState:pso_win_kv_write];
        [enc setBuffer:ws_kv_chunk
               offset:static_cast<NSUInteger>(t_begin) * hd * sizeof(float)
              atIndex:0];
        [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
               offset:0
              atIndex:1];
        [enc setBytes:&wp length:sizeof(wp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      cs.switch_bucket("mla_proj");
      encode_linear(cs, ws_attn_out, blk.wo_a, ws_wo_a_out, total_rows,
                    static_cast<std::uint32_t>(cfg.o_groups), 1.0F, true);
      encode_linear(cs, ws_wo_a_out, blk.wo_b, ws_x_sub, total_rows, 1U, 1.0F,
                    true);
      return;
    }

    // Precompute per-slot compression/indexer metadata before batched projections
    const std::size_t n_bs = batch_slots.size();
    const bool b_has_comp = (ratio > 0 && blk.has_compressor);
    const bool b_has_idx = (ratio > 0 && blk.has_indexer);
    const std::uint32_t b_cand_blk_sz =
        static_cast<std::uint32_t>(std::max(1, cfg.candidate_block_size));
    const std::uint32_t b_max_cand_blks =
        static_cast<std::uint32_t>(std::max(1, cfg.candidate_topk_blocks));
    const std::uint32_t b_cand_limit = b_max_cand_blks * b_cand_blk_sz;
    std::vector<std::uint32_t> slot_total_comp(n_bs, 0U);
    std::vector<std::uint32_t> slot_prev_comp(n_bs, 0U);
    std::vector<std::uint32_t> slot_new_lat(n_bs, 0U);
    std::vector<std::uint32_t> slot_max_comp_len(n_bs, 1U);
    std::vector<std::uint32_t> slot_comp_k(n_bs, 0U);
    std::vector<std::uint8_t> slot_skip_idx_empty(n_bs, 0U);
    std::vector<std::uint8_t> slot_trivial_idx_topk(n_bs, 0U);
    bool all_skip_idx_q_path =
        !disable_batch_smallops && !disable_mla_csa2_v5 && !row_exact_mode &&
        b_has_idx;
    if (ratio > 0) {
      for (std::size_t bi = 0; bi < n_bs; ++bi) {
        const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[bi]);
        const std::uint32_t tot_c = (sp + seq_len) / static_cast<std::uint32_t>(ratio);
        const std::uint32_t prv_c = sp / static_cast<std::uint32_t>(ratio);
        slot_total_comp[bi] = tot_c;
        slot_prev_comp[bi] = prv_c;
        slot_new_lat[bi] = tot_c - prv_c;
        slot_max_comp_len[bi] = max_context / static_cast<std::uint32_t>(ratio);
        const bool sk_e = b_has_idx && (tot_c == 0U);
        const bool tr_t = b_has_idx && (tot_c > 0U) &&
                          (tot_c <= static_cast<std::uint32_t>(cfg.index_topk)) &&
                          (tot_c <= b_cand_limit) &&
                          (pso_idx_topk_r256 != nil);
        slot_skip_idx_empty[bi] = sk_e ? 1U : 0U;
        slot_trivial_idx_topk[bi] = tr_t ? 1U : 0U;
        if (!sk_e && !tr_t) {
          all_skip_idx_q_path = false;
        }
      }
    } else {
      all_skip_idx_q_path = false;
    }

    // 1. Batched linear Q & Window KV projections across all `total_rows`
    const bool overlap_batched_attn =
        cs.concurrent && !disable_fused_hc && (total_rows <= 8U) &&
        (batch_slots.size() > 1U);
    bool batched_pre_proj_done = false;
    bool batched_idx_q_done = false;
    bool batched_kv_rope_fused = false;
    if (overlap_batched_attn) {
      const float eps = static_cast<float>(cfg.rms_norm_eps);
      const bool has_comp = b_has_comp;
      const bool has_idx = b_has_idx;
      const std::uint32_t inh = static_cast<std::uint32_t>(cfg.index_n_heads);
      const std::uint32_t ihd = static_cast<std::uint32_t>(cfg.index_head_dim);
      cs.switch_bucket("mla_proj");
      // Disjoint split-K slices: wq_a -> offset 0, wkv -> offset kSplitKSliceBudgetBytes
      std::uint32_t b_wqa_sk = 1U;
      std::uint32_t b_wkv_sk = 1U;
      const bool use_batched_ov_q8_nax =
          !disable_smallm_nax && !disable_fast_linear && total_rows >= 2U &&
          total_rows <= 8U && blk.wq_a.is_q8() && blk.wkv.is_q8() &&
          (blk.wq_a.cols >= 64) && ((blk.wq_a.cols & 63) == 0) &&
          (blk.wkv.cols >= 64) && ((blk.wkv.cols & 63) == 0);
      std::uint32_t b_wqa_div = 1U, b_wkv_div = 1U;
      const bool use_b_ov_q8_v5_multi =
          blk.wq_a.is_q8() && blk.wkv.is_q8() &&
          pick_q8_v5_multi(total_rows, static_cast<std::uint32_t>(blk.wq_a.rows), 1U,
                           static_cast<std::uint32_t>(blk.wq_a.cols),
                           static_cast<std::uint32_t>(blk.wq_a.padded_k > 0 ? blk.wq_a.padded_k : align_up64(blk.wq_a.cols, 64ULL)),
                           b_wqa_div) != nil &&
          pick_q8_v5_multi(total_rows, static_cast<std::uint32_t>(blk.wkv.rows), 1U,
                           static_cast<std::uint32_t>(blk.wkv.cols),
                           static_cast<std::uint32_t>(blk.wkv.padded_k > 0 ? blk.wkv.padded_k : align_up64(blk.wkv.cols, 64ULL)),
                           b_wkv_div) != nil;
      if (use_b_ov_q8_v5_multi) {
        encode_linear(cs, ws_x_norm, blk.wq_a, ws_qa, total_rows, 1U, 1.0F, true);
        encode_linear(cs, ws_x_norm, blk.wkv, ws_kva, total_rows, 1U, 1.0F, false);
      } else if (use_batched_ov_q8_nax) {
        b_wqa_sk = encode_q8_smallm_nax_part(cs, ws_x_norm, blk.wq_a, ws_qa, 0U,
                                             total_rows, 1U, true, true);
        b_wkv_sk = encode_q8_smallm_nax_part(
            cs, ws_x_norm, blk.wkv, ws_kva, kSplitKSliceBudgetBytes, total_rows,
            1U, true, false);
      } else {
        encode_linear(cs, ws_x_norm, blk.wq_a, ws_qa, total_rows, 1U, 1.0F,
                      true);
        encode_linear(cs, ws_x_norm, blk.wkv, ws_kva, total_rows, 1U, 1.0F,
                      true);
      }
      if (has_comp) {
        encode_linear(cs, ws_x_norm, blk.comp_wkv, ws_c_kv, total_rows, 1U, 1.0F,
                      blk.comp_wkv.is_mivfp4());
        if (ratio > 1) {
          encode_linear(cs, ws_x_norm, blk.comp_wgate, ws_c_sc, total_rows, 1U,
                        1.0F, blk.comp_wgate.is_mivfp4());
        }
      }
      if (has_idx && !all_skip_idx_q_path) {
        const float w_scale = 1.0F / (std::sqrt(static_cast<float>(ihd)) *
                                      std::sqrt(static_cast<float>(inh)));
        encode_linear(cs, ws_x_norm, blk.idx_weights_proj, ws_idx_w, total_rows,
                      1U, w_scale, blk.idx_weights_proj.is_mivfp4());
      }
      if (deferred_hc != nullptr) {
        encode_hc_mix_only(
            cs, *static_cast<const MatWeightRef *>(deferred_hc->fn), total_rows,
            false);
      }
      batched_pre_proj_done = true;

      if (b_wqa_sk > 1U || b_wkv_sk > 1U) {
        bool bar = true;
        if (b_wqa_sk > 1U) {
          encode_splitk_reduce(
              cs, ws_splitk_part, 0U, ws_qa,
              total_rows * static_cast<std::uint32_t>(blk.wq_a.rows), b_wqa_sk,
              bar);
          bar = false;
        }
        if (b_wkv_sk > 1U) {
          encode_splitk_reduce(
              cs, ws_splitk_part, kSplitKSliceBudgetBytes, ws_kva,
              total_rows * static_cast<std::uint32_t>(blk.wkv.rows), b_wkv_sk,
              bar);
        }
      }

      encode_rmsnorm(cs, ws_qa, blk.q_norm, ws_qr, total_rows, q_lora, eps, true);
      const bool use_b_kv_norm_rope =
          !disable_batch_smallops && !disable_mla_csa2_v5 && !row_exact_mode &&
          (rd > 0U) && ((rd & 1U) == 0U) && (rd <= hd) &&
          (pso_rmsnorm_rope != nil) && (batch_slots.size() > 1U) && (total_rows <= 16U);
      if (use_b_kv_norm_rope) {
        Dsv41RmsNormRopeParamsHost krp{total_rows, hd, rd, 0U, eps, 1U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_rmsnorm_rope];
        [enc setBuffer:ws_kva offset:0 atIndex:0];
        set_plane(enc, blk.kv_norm.p0, 1);
        [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                offset:0
               atIndex:2];
        [enc setBuffer:ws_kv_chunk offset:0 atIndex:3];
        [enc setBytes:&krp length:sizeof(krp) atIndex:4];
        [enc setBuffer:ws_pos_buf offset:batch_pos_offset_bytes atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(total_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        batched_kv_rope_fused = true;
      } else {
        encode_rmsnorm(cs, ws_kva, blk.kv_norm, ws_kv_chunk, total_rows, hd, eps,
                       false);
      }
      if (deferred_hc != nullptr) {
        encode_hc_sinkhorn_only(
            cs, *static_cast<const MatWeightRef *>(deferred_hc->scale),
            *static_cast<const MatWeightRef *>(deferred_hc->base), total_rows,
            false);
      }
      const bool b_idx_q8_nax =
          has_idx && !all_skip_idx_q_path && !blk.idx_wq_b.is_mivfp4() &&
          !disable_smallm_nax && !disable_fast_linear && total_rows >= 2U &&
          total_rows <= 8U && blk.idx_wq_b.is_q8() && (blk.idx_wq_b.cols >= 64) &&
          ((blk.idx_wq_b.cols & 63) == 0);
      if (blk.wq_b.is_mivfp4() && b_idx_q8_nax) {
        // Wave 3: fwht64(wq_b) || idx_wq_b part (slice 8 MiB)
        encode_linear_fwht64_only(cs, ws_qr, blk.wq_b, ws_rot_buf, total_rows,
                                  true);
        const std::uint32_t b_idx_sk = encode_q8_smallm_nax_part(
            cs, ws_qr, blk.idx_wq_b, ws_idx_q, kSplitKSliceBudgetBytes,
            total_rows, 1U, true, false);
        // Wave 4: wq_b part (slice 0) || idx_wq_b reduce (slice 8 MiB)
        std::uint32_t b_wqb_sk = 1U;
        encode_linear_mivfp4_post_fwht(cs, ws_rot_buf, blk.wq_b, ws_q,
                                       total_rows, true, true, true, &b_wqb_sk);
        if (b_idx_sk > 1U) {
          encode_splitk_reduce(
              cs, ws_splitk_part, kSplitKSliceBudgetBytes, ws_idx_q,
              total_rows * static_cast<std::uint32_t>(blk.idx_wq_b.rows),
              b_idx_sk, false);
        }
        // Wave 4b: wq_b reduce (slice 0)
        if (b_wqb_sk > 1U) {
          encode_splitk_reduce(
              cs, ws_splitk_part, 0U, ws_q,
              total_rows * static_cast<std::uint32_t>(blk.wq_b.rows), b_wqb_sk,
              true);
        }
        batched_idx_q_done = true;
      } else {
        encode_linear(cs, ws_qr, blk.wq_b, ws_q, total_rows, 1U, 1.0F, true);
        if (has_idx && !all_skip_idx_q_path && !blk.idx_wq_b.is_mivfp4()) {
          encode_linear(cs, ws_qr, blk.idx_wq_b, ws_idx_q, total_rows, 1U, 1.0F,
                        true);
          batched_idx_q_done = true;
        }
      }
    } else {
      cs.switch_bucket("mla_proj");
      encode_linear(cs, ws_x_norm, blk.wq_a, ws_qa, total_rows);
      encode_rmsnorm(cs, ws_qa, blk.q_norm, ws_qr, total_rows, q_lora,
                     static_cast<float>(cfg.rms_norm_eps));
      encode_linear(cs, ws_qr, blk.wq_b, ws_q, total_rows);

      encode_linear(cs, ws_x_norm, blk.wkv, ws_kva, total_rows);
      encode_rmsnorm(cs, ws_kva, blk.kv_norm, ws_kv_chunk, total_rows, hd,
                     static_cast<float>(cfg.rms_norm_eps));
    }

    // Apply RoPE to Q and Window KV (per-slot start_pos or immutable pos slice if batched)
    cs.switch_bucket("indexer");
    if (batch_slots.size() == 1U) {
      const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[0]);
      encode_rope(cs, ws_q, use_yarn, 1U, seq_len, n_heads, hd, sp, false);
      encode_rope(cs, ws_kv_chunk, use_yarn, 1U, seq_len, 1U, hd, sp, false);
    } else {
      encode_rope(cs, ws_q, use_yarn, total_rows, 1U, n_heads, hd, 0U, false,
                  ws_pos_buf, batch_pos_offset_bytes);
      if (!batched_kv_rope_fused) {
        encode_rope(cs, ws_kv_chunk, use_yarn, total_rows, 1U, 1U, hd, 0U,
                    false, ws_pos_buf, batch_pos_offset_bytes);
      }
    }

    const bool use_idx_bf16_v2 =
        !disable_indexer_v2 && is_apple10 && !disable_nax_indexer &&
        !row_exact_mode && (seq_len >= 128U) && (batch_slots.size() == 1U) &&
        (cfg.index_n_heads == 32) && (cfg.index_head_dim == 128) &&
        (pso_fp4_act_coal_bf16 != nil) && (pso_idx_score_nax_bf16_bt2 != nil) &&
        (pso_idx_score_nax_bf16_cand != nil);

    // Batched compressor & indexer linear projections over all `total_rows`
    if (ratio > 0 && blk.has_compressor && !batched_pre_proj_done) {
      encode_indexer_bf16_linear(cs, ws_x_norm, blk.comp_wkv, ws_c_kv,
                                 total_rows);
      if (ratio > 1) {
        encode_indexer_bf16_linear(cs, ws_x_norm, blk.comp_wgate, ws_c_sc,
                                   total_rows);
      }
    }
    if (ratio > 1 && blk.has_compressor && seq_len > 1U && seq_len <= 16U &&
        batch_slots.size() <= max_concurrency &&
        static_cast<std::size_t>(layer_id) < ws_comp_verify_kv.size() &&
        ws_comp_verify_kv[static_cast<std::size_t>(layer_id)] != nil) {
      for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
        const NSUInteger src_off =
            static_cast<NSUInteger>(bi) * seq_len * hd * sizeof(float);
        const NSUInteger dst_off =
            static_cast<NSUInteger>(bi) * 16ULL * hd * sizeof(float);
        encode_copy_f32(cs, ws_c_kv, src_off,
                        ws_comp_verify_kv[static_cast<std::size_t>(layer_id)], dst_off,
                        seq_len * hd, /*need_barrier=*/(bi == 0U));
        encode_copy_f32(cs, ws_c_sc, src_off,
                        ws_comp_verify_sc[static_cast<std::size_t>(layer_id)], dst_off,
                        seq_len * hd, /*need_barrier=*/false);
      }
    }
    if (ratio > 0 && blk.has_indexer && !all_skip_idx_q_path) {
      const std::uint32_t inh = static_cast<std::uint32_t>(cfg.index_n_heads);
      const std::uint32_t ihd = static_cast<std::uint32_t>(cfg.index_head_dim);
      if (!batched_idx_q_done) {
        encode_linear(cs, ws_qr, blk.idx_wq_b, ws_idx_q, total_rows);
      }
      if (batch_slots.size() == 1U) {
        encode_rope(cs, ws_idx_q, use_yarn, 1U, seq_len, inh, ihd,
                    static_cast<std::uint32_t>(slot_start_pos[0]), false);
      } else {
        encode_rope(cs, ws_idx_q, use_yarn, total_rows, 1U, inh,
                    ihd, 0U, false, ws_pos_buf, batch_pos_offset_bytes);
      }
      encode_fp4_act_quant_dual(cs, ws_idx_q, ws_idx_q_f16,
                                total_rows * inh * ihd, true, use_idx_bf16_v2);
      if (!batched_pre_proj_done) {
        const float w_scale = 1.0F / (std::sqrt(static_cast<float>(ihd)) *
                                      std::sqrt(static_cast<float>(inh)));
        encode_indexer_bf16_linear(cs, ws_x_norm, blk.idx_weights_proj,
                                   ws_idx_w, total_rows, w_scale);
      }
    }

    // 2. Per-slot Compressor state update, Indexer retrieval, Window KV update, CSA2 Sparse Attention
    const std::int32_t kv_own = kv_owner_layer[static_cast<std::size_t>(layer_id)];
    const std::int32_t idx_own = index_owner_layer[static_cast<std::size_t>(layer_id)];
    struct PendingIdxJob {
      std::size_t bi = 0;
      id<MTLBuffer> k_cache_buf = nil;
      std::uint32_t row_off = 0;
      std::uint32_t sp = 0;
      std::uint32_t total_comp = 0;
      std::uint32_t max_comp_len = 1;
      std::uint32_t comp_k = 0;
      std::uint32_t score_cols = 0;
      bool use_compact_cand = false;
      NSUInteger score_byte_off = 0;
    };
    const bool wave_par_idx =
        !disable_batch_smallops && (batch_slots.size() > 1U) && (seq_len <= 8U) &&
        b_has_idx;
    const std::uint32_t inh_w = static_cast<std::uint32_t>(cfg.index_n_heads);
    const std::uint32_t ihd_w = static_cast<std::uint32_t>(cfg.index_head_dim);
    const std::int32_t c_src_l_w = cfg.candidate_source_layer_id;
    const bool is_cand_src_w = (layer_id == c_src_l_w);
    const bool c_src_ratio_match_w =
        (c_src_l_w >= 0 &&
         static_cast<std::size_t>(c_src_l_w) < cfg.compress_ratios.size() &&
         static_cast<std::size_t>(layer_id) < cfg.compress_ratios.size() &&
         cfg.compress_ratios[static_cast<std::size_t>(c_src_l_w)] ==
             cfg.compress_ratios[static_cast<std::size_t>(layer_id)]);
    const bool use_idx_nax_w =
        is_apple10 && !disable_nax_indexer && !row_exact_mode &&
        (inh_w == 32U) && (ihd_w == 128U);
    const bool uses_cands_w =
        (c_src_l_w >= 0 && c_src_l_w < layer_id && c_src_ratio_match_w &&
         (use_idx_nax_w
              ? (ws_shared_cand_ids[static_cast<std::size_t>(c_src_l_w)] != nil &&
                 ws_shared_cand_cnt[static_cast<std::size_t>(c_src_l_w)] != nil)
              : (ws_shared_cands[static_cast<std::size_t>(c_src_l_w)] != nil)));
    std::vector<PendingIdxJob> pending_idx_jobs;
    std::vector<std::size_t> pending_trivial_slots;
    std::uint64_t pending_score_cells = 0ULL;

    for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
      cs.switch_bucket("indexer");
      SlotState *sl = batch_slots[bi];
      const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[bi]);
      const std::uint32_t row_off = static_cast<std::uint32_t>(bi) * seq_len;
      const NSUInteger q_byte_off =
          static_cast<NSUInteger>(row_off) * nhd * sizeof(float);
      const NSUInteger kv_byte_off =
          static_cast<NSUInteger>(row_off) * hd * sizeof(float);
      const NSUInteger xnorm_byte_off =
          static_cast<NSUInteger>(row_off) * cfg.hidden_size * sizeof(float);

      const std::uint32_t total_compress_len = slot_total_comp[bi];
      const std::uint32_t prev_compress_len = slot_prev_comp[bi];
      const std::uint32_t new_latents = slot_new_lat[bi];
      const std::uint32_t max_comp_len = slot_max_comp_len[bi];
      std::uint32_t comp_k = 0U;

      if (ratio > 0) {
        const NSUInteger lat_off =
            static_cast<NSUInteger>(row_off) * hd * sizeof(float);

        if (blk.has_compressor) {
          if (ratio == 1) {
            Dsv41RmsNormParamsHost rnp{seq_len, hd, 0U,
                                       static_cast<float>(cfg.rms_norm_eps)};
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:ws_c_kv offset:kv_byte_off atIndex:0];
            set_plane(enc, blk.comp_norm.p0, 1);
            [enc setBuffer:ws_latents offset:lat_off atIndex:2];
            [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
            [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            encode_comp_pool_r2(
                cs, ws_c_kv, kv_byte_off, ws_c_sc, kv_byte_off,
                blk.comp_norm.p0,
                sl->comp_kv_state[static_cast<std::size_t>(layer_id)],
                sl->comp_sc_state[static_cast<std::size_t>(layer_id)],
                ws_kva, kv_byte_off, seq_len, hd,
                static_cast<std::uint32_t>(ratio), sp, new_latents);
            if (new_latents > 0U) {
              Dsv41RmsNormParamsHost rnp{new_latents, hd, 0U,
                                         static_cast<float>(cfg.rms_norm_eps)};
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:pso_rmsnorm];
              [enc setBuffer:ws_kva offset:kv_byte_off atIndex:0];
              set_plane(enc, blk.comp_norm.p0, 1);
              [enc setBuffer:ws_latents offset:lat_off atIndex:2];
              [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
              [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake(new_latents, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          }
        }

        // Indexer key update (on un-rotated latents)
        if (blk.has_indexer && total_compress_len > 0U) {
          comp_k = static_cast<std::uint32_t>(
              std::min<std::uint32_t>(cfg.index_topk, total_compress_len));
          const std::uint32_t ihd = static_cast<std::uint32_t>(cfg.index_head_dim);
          if (blk.has_indexer_k && new_latents > 0U) {
            if (!disable_indexer_v2 && is_apple10 && !row_exact_mode &&
                !blk.idx_wk.is_f32() && new_latents >= 256U &&
                (((ihd + 31U) / 32U) * ((new_latents + 63U) / 64U)) >= 48U &&
                (hd >= 32U) && ((hd & 31U) == 0U) &&
                (pso_direct_linear_bf16_nax != nil)) {
              Dsv41DirectLinearParamsHost dlp{new_latents, ihd, hd, 0U, 1.0F};
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:pso_direct_linear_bf16_nax];
              [enc setBuffer:ws_latents offset:lat_off atIndex:0];
              set_plane(enc, blk.idx_wk.p0, 1);
              [enc setBuffer:ws_qa offset:0 atIndex:2];
              [enc setBytes:&dlp length:sizeof(dlp) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake((ihd + 31U) / 32U,
                                                    (new_latents + 63U) / 64U, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              Dsv41DirectLinearParamsHost dlp{new_latents, ihd, hd,
                                              blk.idx_wk.is_f32() ? 1U : 0U, 1.0F};
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:pso_direct_linear];
              [enc setBuffer:ws_latents offset:lat_off atIndex:0];
              set_plane(enc, blk.idx_wk.p0, 1);
              [enc setBuffer:ws_qa offset:0 atIndex:2];
              [enc setBytes:&dlp length:sizeof(dlp) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake((ihd + 3U) / 4U, new_latents, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
              Dsv41RmsNormParamsHost rnp{new_latents, ihd, 0U,
                                         static_cast<float>(cfg.rms_norm_eps)};
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:pso_rmsnorm];
              [enc setBuffer:ws_qa offset:0 atIndex:0];
              set_plane(enc, blk.idx_k_norm.p0, 1);
              [enc setBuffer:ws_idx_k offset:0 atIndex:2];
              [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
              [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake(new_latents, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            std::vector<std::int32_t> kpos(new_latents);
            for (std::uint32_t j = 0; j < new_latents; ++j) {
              kpos[j] = static_cast<std::int32_t>((prev_compress_len + j) *
                                                  static_cast<std::uint32_t>(ratio));
            }
            const NSUInteger kpos_off = append_pos_slice(kpos);
            encode_rope(cs, ws_idx_k, true, 1U, new_latents, 1U, ihd, 0U, false,
                        ws_pos_buf, kpos_off);
            encode_fp4_act_quant(cs, ws_idx_k, new_latents * ihd);
            {
              Dsv41IndexerKStoreParamsHost ikp{
                  1U, new_latents, ihd, prev_compress_len, max_comp_len};
              const std::uint32_t tot = new_latents * ihd;
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:pso_idx_k_store];
              [enc setBuffer:ws_idx_k offset:0 atIndex:0];
              [enc setBuffer:sl->index_k_cache[static_cast<std::size_t>(layer_id)]
                     offset:0
                    atIndex:1];
              [enc setBytes:&ikp length:sizeof(ikp) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          }

          // Score against owner's index_k_cache (or defer to concurrent waves / trivial topk fill)
          id<MTLBuffer> k_cache_buf =
              (kv_own >= 0 &&
               sl->index_k_cache[static_cast<std::size_t>(kv_own)] != nil)
                  ? sl->index_k_cache[static_cast<std::size_t>(kv_own)]
                  : ws_dummy_norm;
          if (!disable_batch_smallops && !disable_mla_csa2_v5 && !row_exact_mode &&
              slot_trivial_idx_topk[bi]) {
            pending_trivial_slots.push_back(bi);
          } else if (wave_par_idx) {
            const bool use_cc =
                use_idx_nax_w && uses_cands_w && (total_compress_len > b_cand_limit);
            const std::uint32_t sc_cols =
                use_cc ? b_cand_limit : total_compress_len;
            const std::uint64_t need_cells = align_up64(
                static_cast<std::uint64_t>(seq_len) * sc_cols, 64ULL);
            pending_idx_jobs.push_back(PendingIdxJob{
                .bi = bi,
                .k_cache_buf = k_cache_buf,
                .row_off = row_off,
                .sp = sp,
                .total_comp = total_compress_len,
                .max_comp_len = max_comp_len,
                .comp_k = comp_k,
                .score_cols = sc_cols,
                .use_compact_cand = use_cc,
                .score_byte_off = static_cast<NSUInteger>(pending_score_cells * sizeof(float)),
            });
            pending_score_cells += need_cells;
          } else {
            encode_indexer_for_slot(cs, layer_id, k_cache_buf, row_off, seq_len, sp,
                                    static_cast<std::uint32_t>(ratio),
                                    total_compress_len, max_comp_len, comp_k,
                                    use_idx_bf16_v2);
          }
        } else if (idx_own >= 0 && total_compress_len > 0U) {
          comp_k = static_cast<std::uint32_t>(
              std::min<std::uint32_t>(cfg.index_topk, total_compress_len));
        }

        // Rotate completed latents & store into compress_kv_cache AFTER Indexer key update
        if (blk.has_compressor && new_latents > 0U) {
          std::vector<std::int32_t> kpos(new_latents);
          for (std::uint32_t j = 0; j < new_latents; ++j) {
            kpos[j] = static_cast<std::int32_t>((prev_compress_len + j) *
                                                static_cast<std::uint32_t>(ratio));
          }
          const NSUInteger kpos_off = append_pos_slice(kpos);
          id<MTLBuffer> lat_src = ws_latents;
          NSUInteger lat_src_off = lat_off;
          if (lat_src_off != 0U) {
            encode_copy_f32(cs, ws_latents, lat_off, ws_qa, 0, new_latents * hd);
            lat_src = ws_qa;
            lat_src_off = 0U;
          }
          encode_rope(cs, lat_src, true, 1U, new_latents, 1U, hd, 0U, false,
                      ws_pos_buf, kpos_off);
          {
            Dsv41CompressKvStoreParamsHost ckp{
                1U,
                new_latents,
                hd,
                prev_compress_len,
                max_comp_len,
                use_fp4_compress_kv ? 1U : 0U,
                compress_record_bytes,
            };
            const std::uint32_t tot =
                use_fp4_compress_kv ? (new_latents * (hd / 16U))
                                    : (new_latents * hd);
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_comp_kv_store];
            [enc setBuffer:lat_src offset:lat_src_off atIndex:0];
            [enc setBuffer:sl->compress_kv_cache[static_cast<std::size_t>(layer_id)]
                   offset:0
                  atIndex:1];
            [enc setBytes:&ckp length:sizeof(ckp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
      }

      slot_comp_k[bi] = comp_k;
      (void)q_byte_off;
      (void)xnorm_byte_off;
    }

    // Concurrent wave-parallel indexer for batched trivial fills & multi-slot score/cand/topk
    if (!pending_trivial_slots.empty() || !pending_idx_jobs.empty()) {
      cs.switch_bucket("indexer");
      id<MTLBuffer> cand_mask_buf =
          (c_src_l_w >= 0 && ws_shared_cands[static_cast<std::size_t>(c_src_l_w)] != nil)
              ? ws_shared_cands[static_cast<std::size_t>(c_src_l_w)]
              : ws_dummy_norm;
      id<MTLBuffer> cand_ids_buf =
          (c_src_l_w >= 0 && ws_shared_cand_ids[static_cast<std::size_t>(c_src_l_w)] != nil)
              ? ws_shared_cand_ids[static_cast<std::size_t>(c_src_l_w)]
              : ws_dummy_opt;
      id<MTLBuffer> cand_cnt_buf =
          (c_src_l_w >= 0 && ws_shared_cand_cnt[static_cast<std::size_t>(c_src_l_w)] != nil)
              ? ws_shared_cand_cnt[static_cast<std::size_t>(c_src_l_w)]
              : ws_dummy_opt;

      for (std::size_t ti = 0; ti < pending_trivial_slots.size(); ++ti) {
        const std::size_t bi = pending_trivial_slots[ti];
        const std::uint32_t row_off = static_cast<std::uint32_t>(bi) * seq_len;
        const std::uint32_t tot_c = slot_total_comp[bi];
        const std::uint32_t ck = slot_comp_k[bi];
        const NSUInteger topk_row_stride =
            static_cast<NSUInteger>(std::max(1, cfg.index_topk));
        const NSUInteger st_off =
            static_cast<NSUInteger>(row_off) * topk_row_stride * sizeof(std::int32_t);
        Dsv41IndexerTopkParamsHost tp_h{
            seq_len,
            tot_c,
            tot_c,
            ck,
            static_cast<std::uint32_t>(ratio),
            static_cast<std::uint32_t>(slot_start_pos[bi]),
            seq_len,
            0U,
            tot_c,
            0U,
            b_max_cand_blks,
            b_cand_blk_sz,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute(ti == 0U);
        [enc setComputePipelineState:pso_idx_topk_r256];
        [enc setBuffer:ws_idx_scores offset:0 atIndex:0];
        [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:2];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
        [enc setBuffer:ws_shared_topk[static_cast<std::size_t>(layer_id)]
                offset:st_off
               atIndex:4];
        [enc setBytes:&tp_h length:sizeof(tp_h) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      if (!pending_idx_jobs.empty()) {
        if (pending_score_cells <= ws_idx_score_cells) {
          // Wave 1: all slots' idx_score concurrently
          for (std::size_t ji = 0; ji < pending_idx_jobs.size(); ++ji) {
            const auto &jb = pending_idx_jobs[ji];
            const NSUInteger iq_f32_off =
                static_cast<NSUInteger>(jb.row_off) * inh_w * ihd_w * sizeof(float);
            const NSUInteger iq_f16_off =
                static_cast<NSUInteger>(jb.row_off) * inh_w * ihd_w * sizeof(std::uint16_t);
            const NSUInteger iw_off =
                static_cast<NSUInteger>(jb.row_off) * inh_w * sizeof(float);
            const NSUInteger cand_ids_off =
                static_cast<NSUInteger>(jb.row_off) * b_max_cand_blks * sizeof(std::uint32_t);
            const NSUInteger cand_cnt_off =
                static_cast<NSUInteger>(jb.row_off) * sizeof(std::uint32_t);
            id<MTLComputeCommandEncoder> enc = cs.next_compute(ji == 0U);
            if (use_idx_nax_w) {
              Dsv41IndexerScoreNaxParamsHost sp_h{
                  1U, seq_len, jb.total_comp, jb.score_cols, inh_w, ihd_w,
                  jb.sp, static_cast<std::uint32_t>(ratio), jb.max_comp_len,
                  jb.use_compact_cand ? 1U : 0U, b_max_cand_blks, b_cand_blk_sz,
              };
              if (jb.use_compact_cand || seq_len == 1U) {
                [enc setComputePipelineState:pso_idx_score_nax_cand];
                [enc setBuffer:ws_idx_q_f16 offset:iq_f16_off atIndex:0];
                [enc setBuffer:jb.k_cache_buf offset:0 atIndex:1];
                [enc setBuffer:ws_idx_w offset:iw_off atIndex:2];
                [enc setBuffer:jb.use_compact_cand ? cand_ids_buf : ws_dummy_opt
                        offset:jb.use_compact_cand ? cand_ids_off : 0
                       atIndex:3];
                [enc setBuffer:jb.use_compact_cand ? cand_cnt_buf : ws_dummy_opt
                        offset:jb.use_compact_cand ? cand_cnt_off : 0
                       atIndex:4];
                [enc setBuffer:ws_idx_scores offset:jb.score_byte_off atIndex:5];
                [enc setBytes:&sp_h length:sizeof(sp_h) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((jb.score_cols + 255U) / 256U, seq_len, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              } else {
                [enc setComputePipelineState:pso_idx_score_nax_bt2];
                [enc setBuffer:ws_idx_q_f16 offset:iq_f16_off atIndex:0];
                [enc setBuffer:jb.k_cache_buf offset:0 atIndex:1];
                [enc setBuffer:ws_idx_w offset:iw_off atIndex:2];
                [enc setBuffer:ws_idx_scores offset:jb.score_byte_off atIndex:3];
                [enc setBytes:&sp_h length:sizeof(sp_h) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((jb.score_cols + 255U) / 256U,
                                                      (seq_len + 1U) / 2U, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              }
            } else {
              Dsv41IndexerScoreParamsHost sp_h{
                  1U, seq_len, jb.total_comp, inh_w, ihd_w, jb.sp,
                  static_cast<std::uint32_t>(ratio), jb.max_comp_len, jb.total_comp,
              };
              [enc setComputePipelineState:pso_idx_score];
              [enc setBuffer:ws_idx_q offset:iq_f32_off atIndex:0];
              [enc setBuffer:jb.k_cache_buf offset:0 atIndex:1];
              [enc setBuffer:ws_idx_w offset:iw_off atIndex:2];
              [enc setBuffer:ws_idx_scores offset:jb.score_byte_off atIndex:3];
              [enc setBytes:&sp_h length:sizeof(sp_h) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake((jb.total_comp + 3U) / 4U, seq_len, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          }
          // Wave 2: all slots' idx_cand concurrently (if candidate source layer)
          if (is_cand_src_w) {
            for (std::size_t ji = 0; ji < pending_idx_jobs.size(); ++ji) {
              const auto &jb = pending_idx_jobs[ji];
              const NSUInteger cand_mask_off =
                  static_cast<NSUInteger>(jb.row_off) * jb.max_comp_len;
              const NSUInteger cand_ids_off =
                  static_cast<NSUInteger>(jb.row_off) * b_max_cand_blks * sizeof(std::uint32_t);
              const NSUInteger cand_cnt_off =
                  static_cast<NSUInteger>(jb.row_off) * sizeof(std::uint32_t);
              Dsv41IndexerCandParamsHost cp_h{
                  1U, seq_len, jb.total_comp, static_cast<std::uint32_t>(ratio),
                  jb.sp, b_max_cand_blks, b_cand_blk_sz,
                  use_idx_nax_w ? jb.total_comp : jb.max_comp_len,
              };
              id<MTLComputeCommandEncoder> enc = cs.next_compute(ji == 0U);
              if (use_idx_nax_w) {
                [enc setComputePipelineState:pso_idx_cand_r256];
                [enc setBuffer:ws_idx_scores offset:jb.score_byte_off atIndex:0];
                [enc setBuffer:cand_ids_buf offset:cand_ids_off atIndex:1];
                [enc setBuffer:cand_cnt_buf offset:cand_cnt_off atIndex:2];
                [enc setBytes:&cp_h length:sizeof(cp_h) atIndex:3];
              } else {
                [enc setComputePipelineState:pso_idx_cand];
                [enc setBuffer:ws_idx_scores offset:jb.score_byte_off atIndex:0];
                [enc setBuffer:cand_mask_buf offset:cand_mask_off atIndex:1];
                [enc setBytes:&cp_h length:sizeof(cp_h) atIndex:2];
              }
              [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          }
          // Wave 3: all slots' idx_topk concurrently
          for (std::size_t ji = 0; ji < pending_idx_jobs.size(); ++ji) {
            const auto &jb = pending_idx_jobs[ji];
            const NSUInteger topk_row_stride =
                static_cast<NSUInteger>(std::max(1, cfg.index_topk));
            const NSUInteger st_off =
                static_cast<NSUInteger>(jb.row_off) * topk_row_stride * sizeof(std::int32_t);
            const NSUInteger cand_mask_off =
                static_cast<NSUInteger>(jb.row_off) * jb.max_comp_len;
            const NSUInteger cand_ids_off =
                static_cast<NSUInteger>(jb.row_off) * b_max_cand_blks * sizeof(std::uint32_t);
            const NSUInteger cand_cnt_off =
                static_cast<NSUInteger>(jb.row_off) * sizeof(std::uint32_t);
            Dsv41IndexerTopkParamsHost tp_h{
                seq_len, jb.total_comp, jb.score_cols, jb.comp_k,
                static_cast<std::uint32_t>(ratio), jb.sp, seq_len,
                (!use_idx_nax_w && uses_cands_w) ? 1U : 0U, jb.max_comp_len,
                jb.use_compact_cand ? 1U : 0U, b_max_cand_blks, b_cand_blk_sz,
            };
            id<MTLComputeCommandEncoder> enc = cs.next_compute(ji == 0U);
            if (use_idx_nax_w) {
              [enc setComputePipelineState:pso_idx_topk_r256];
              [enc setBuffer:ws_idx_scores offset:jb.score_byte_off atIndex:0];
              [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
              [enc setBuffer:jb.use_compact_cand ? cand_ids_buf : ws_dummy_opt
                      offset:jb.use_compact_cand ? cand_ids_off : 0
                     atIndex:2];
              [enc setBuffer:jb.use_compact_cand ? cand_cnt_buf : ws_dummy_opt
                      offset:jb.use_compact_cand ? cand_cnt_off : 0
                     atIndex:3];
              [enc setBuffer:ws_shared_topk[static_cast<std::size_t>(layer_id)]
                      offset:st_off
                     atIndex:4];
              [enc setBytes:&tp_h length:sizeof(tp_h) atIndex:5];
            } else {
              [enc setComputePipelineState:pso_idx_topk];
              [enc setBuffer:ws_idx_scores offset:jb.score_byte_off atIndex:0];
              [enc setBuffer:uses_cands_w ? cand_mask_buf : ws_dummy_norm
                      offset:uses_cands_w ? cand_mask_off : 0
                     atIndex:1];
              [enc setBuffer:ws_shared_topk[static_cast<std::size_t>(layer_id)]
                      offset:st_off
                     atIndex:2];
              [enc setBytes:&tp_h length:sizeof(tp_h) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        } else {
          for (const auto &jb : pending_idx_jobs) {
            encode_indexer_for_slot(cs, layer_id, jb.k_cache_buf, jb.row_off, seq_len,
                                    jb.sp, static_cast<std::uint32_t>(ratio),
                                    jb.total_comp, jb.max_comp_len, jb.comp_k,
                                    use_idx_bf16_v2);
          }
        }
      }
    }

    // CSA2 Sparse Attention + Inverse Interleaved RoPE + Window Ring Write
    cs.switch_bucket("csa2_attn");
    {
      const bool use_fast_csa2 =
          !disable_fast_csa2 && !row_exact_mode && hd == 512U && rd <= 128U;
      const bool batch_par_csa2 =
          batch_slots.size() > 1U && total_rows <= 16U &&
          !disable_concurrent_batch && batch_slots.size() <= 16U;

      if (batch_par_csa2) {
        std::vector<std::uint8_t> used_split(batch_slots.size(), 0U);
        std::vector<std::uint32_t> used_splits_n(batch_slots.size(), 0U);
        std::vector<std::uint8_t> used_mqa(batch_slots.size(), 0U);
        std::vector<std::uint8_t> used_mqa_v5(batch_slots.size(), 0U);
        bool any_split = false;

        // Wave 2a: dispatch all slots' Split-KV Stage 1 (or singlepass V5 / reg / attn) concurrently!
        for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
          SlotState *sl = batch_slots[bi];
          const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[bi]);
          const std::uint32_t row_off = static_cast<std::uint32_t>(bi) * seq_len;
          const NSUInteger q_byte_off =
              static_cast<NSUInteger>(row_off) * nhd * sizeof(float);
          const NSUInteger kv_byte_off =
              static_cast<NSUInteger>(row_off) * hd * sizeof(float);
          const std::uint32_t comp_k = slot_comp_k[bi];
          const std::uint32_t max_comp_len = slot_max_comp_len[bi];
          id<MTLBuffer> comp_buf =
              (kv_own >= 0 &&
               sl->compress_kv_cache[static_cast<std::size_t>(kv_own)] != nil)
                  ? sl->compress_kv_cache[static_cast<std::size_t>(kv_own)]
                  : ws_dummy_norm;
          id<MTLBuffer> topk_buf =
              (idx_own >= 0 && comp_k > 0U &&
               ws_shared_topk[static_cast<std::size_t>(idx_own)] != nil)
                  ? ws_shared_topk[static_cast<std::size_t>(idx_own)]
                  : ws_dummy_opt;
          const NSUInteger topk_row_stride =
              static_cast<NSUInteger>(std::max(1, cfg.index_topk));
          const NSUInteger topk_off =
              (idx_own >= 0 && comp_k > 0U)
                  ? static_cast<NSUInteger>(row_off) * topk_row_stride * sizeof(std::int32_t)
                  : 0U;
          const std::uint32_t eff_keys =
              std::min<std::uint32_t>(sp + seq_len, win) + comp_k;
          const bool use_split_kv =
              (eff_keys >= 64U || options.path_overrides.contains("force_csa2_splitkv"));
          const bool need_bar = (bi == 0U);
          const std::uint32_t win_floor =
              (layer_id >= ced_mid_layer()) ? sl->decoder_win_valid_from : 0U;
          if (use_split_kv) {
            const bool use_mqa = use_fast_csa2 && ((n_heads & 3U) == 0U);
            const bool use_mqa_v5 =
                use_mqa && !disable_batch_smallops && !disable_mla_csa2_v5 &&
                (pso_csa2_mqa_reduce_v5_128t != nil);
            const std::uint32_t num_splits =
                use_mqa_v5
                    ? ((total_rows >= 4U)
                           ? ((eff_keys >= 512U) ? 16U : 8U)
                           : std::max<std::uint32_t>(
                                 1U, std::min<std::uint32_t>(
                                         eff_keys, (eff_keys >= 256U) ? 32U : 16U)))
                    : (use_mqa ? ((eff_keys >= 256U) ? 16U : 8U)
                               : ((eff_keys >= 512U) ? 16U
                                                     : ((eff_keys >= 128U) ? 8U : 4U)));
            const NSUInteger lse_off =
                static_cast<NSUInteger>(row_off) * n_heads * 32U * 2U * sizeof(float);
            const NSUInteger acc_off =
                static_cast<NSUInteger>(row_off) * n_heads * 32U * hd * sizeof(float);
            Dsv41Csa2SplitKvParamsHost skp{
                .bsz = 1U,
                .seq_len = seq_len,
                .heads = n_heads,
                .head_dim = hd,
                .rope_dim = rd,
                .win_size = win,
                .start_pos = sp,
                .comp_k = comp_k,
                .max_compress_len = max_comp_len,
                .is_fp4 = use_fp4_compress_kv ? 1U : 0U,
                .record_bytes = compress_record_bytes,
                .disable_sink = 0U,
                .inverse_rope = 1U,
                .num_splits = num_splits,
                .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
                .win_floor_pos = win_floor,
            };
            id<MTLComputeCommandEncoder> enc = cs.next_compute(need_bar);
            [enc setComputePipelineState:use_mqa ? pso_csa2_mqa_splitkv : pso_csa2_splitkv];
            [enc setBuffer:ws_q offset:q_byte_off atIndex:0];
            [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
                   offset:0
                  atIndex:1];
            [enc setBuffer:comp_buf offset:0 atIndex:2];
            [enc setBuffer:topk_buf offset:topk_off atIndex:3];
            [enc setBuffer:ws_kv_chunk offset:kv_byte_off atIndex:4];
            [enc setBuffer:ws_csa2_split_lse offset:lse_off atIndex:5];
            [enc setBuffer:ws_csa2_split_acc offset:acc_off atIndex:6];
            [enc setBytes:&skp length:sizeof(skp) atIndex:7];
            if (use_mqa) {
              [enc dispatchThreadgroups:MTLSizeMake(seq_len * (n_heads >> 2U), num_splits, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, num_splits, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            used_split[bi] = 1U;
            used_splits_n[bi] = num_splits;
            used_mqa[bi] = use_mqa ? 1U : 0U;
            used_mqa_v5[bi] = use_mqa_v5 ? 1U : 0U;
            any_split = true;
          } else {
            const bool use_sp_v5 =
                !disable_batch_smallops && !disable_mla_csa2_v5 &&
                use_fast_csa2 && ((n_heads & 3U) == 0U) &&
                (pso_csa2_mqa_singlepass_v5 != nil);
            Dsv41Csa2AttnParamsHost ap{
                .bsz = 1U,
                .seq_len = seq_len,
                .heads = n_heads,
                .head_dim = hd,
                .rope_dim = rd,
                .win_size = win,
                .start_pos = sp,
                .comp_k = comp_k,
                .max_compress_len = max_comp_len,
                .is_fp4 = use_fp4_compress_kv ? 1U : 0U,
                .record_bytes = compress_record_bytes,
                .disable_sink = 0U,
                .inverse_rope = 1U,
                .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
                .win_floor_pos = win_floor,
            };
            id<MTLComputeCommandEncoder> enc = cs.next_compute(need_bar);
            [enc setComputePipelineState:use_sp_v5
                                             ? pso_csa2_mqa_singlepass_v5
                                             : (use_fast_csa2 ? pso_csa2_reg_attn
                                                              : pso_csa2_attn)];
            [enc setBuffer:ws_q offset:q_byte_off atIndex:0];
            [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
                   offset:0
                  atIndex:1];
            [enc setBuffer:comp_buf offset:0 atIndex:2];
            set_plane(enc, blk.attn_sink.p0, 3);
            [enc setBuffer:topk_buf offset:topk_off atIndex:4];
            [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                   offset:0
                  atIndex:5];
            [enc setBuffer:ws_attn_out offset:q_byte_off atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc setBuffer:ws_kv_chunk offset:kv_byte_off atIndex:8];
            if (use_sp_v5) {
              [enc dispatchThreadgroups:MTLSizeMake(seq_len * (n_heads >> 2U), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
          }
        }

        // Wave 2b: dispatch all Reduce + window ring writes concurrently!
        bool need_wave2b_bar = true;
        if (any_split) {
          for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
            if (!used_split[bi]) continue;
            const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[bi]);
            const std::uint32_t row_off = static_cast<std::uint32_t>(bi) * seq_len;
            const NSUInteger q_byte_off =
                static_cast<NSUInteger>(row_off) * nhd * sizeof(float);
            const NSUInteger lse_off =
                static_cast<NSUInteger>(row_off) * n_heads * 32U * 2U * sizeof(float);
            const NSUInteger acc_off =
                static_cast<NSUInteger>(row_off) * n_heads * 32U * hd * sizeof(float);
            Dsv41Csa2SplitKvParamsHost skp{
                .bsz = 1U,
                .seq_len = seq_len,
                .heads = n_heads,
                .head_dim = hd,
                .rope_dim = rd,
                .win_size = win,
                .start_pos = sp,
                .comp_k = slot_comp_k[bi],
                .max_compress_len = slot_max_comp_len[bi],
                .is_fp4 = use_fp4_compress_kv ? 1U : 0U,
                .record_bytes = compress_record_bytes,
                .disable_sink = 0U,
                .inverse_rope = 1U,
                .num_splits = used_splits_n[bi],
                .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
                .win_floor_pos = (layer_id >= ced_mid_layer()) ? batch_slots[bi]->decoder_win_valid_from : 0U,
            };
            id<MTLComputeCommandEncoder> enc = cs.next_compute(need_wave2b_bar);
            need_wave2b_bar = false;
            [enc setComputePipelineState:used_mqa_v5[bi]
                                             ? pso_csa2_mqa_reduce_v5_128t
                                             : (used_mqa[bi] ? pso_csa2_mqa_reduce
                                                             : pso_csa2_reduce)];
            [enc setBuffer:ws_csa2_split_lse offset:lse_off atIndex:0];
            [enc setBuffer:ws_csa2_split_acc offset:acc_off atIndex:1];
            set_plane(enc, blk.attn_sink.p0, 2);
            [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                   offset:0
                  atIndex:3];
            [enc setBuffer:ws_attn_out offset:q_byte_off atIndex:4];
            [enc setBytes:&skp length:sizeof(skp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(used_mqa_v5[bi] ? 128 : 32, 1, 1)];
          }
        }
        for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
          SlotState *sl = batch_slots[bi];
          const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[bi]);
          const std::uint32_t row_off = static_cast<std::uint32_t>(bi) * seq_len;
          const std::uint32_t n_write = std::min(seq_len, win);
          const std::uint32_t t_begin = seq_len - n_write;
          Dsv41WindowKvWriteParamsHost wp{1U, n_write, hd, win, sp + t_begin, hd};
          const std::uint32_t tot = n_write * hd;
          id<MTLComputeCommandEncoder> enc = cs.next_compute(need_wave2b_bar);
          need_wave2b_bar = false;
          [enc setComputePipelineState:pso_win_kv_write];
          [enc setBuffer:ws_kv_chunk
                 offset:static_cast<NSUInteger>(row_off + t_begin) * hd * sizeof(float)
                atIndex:0];
          [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
                 offset:0
                atIndex:1];
          [enc setBytes:&wp length:sizeof(wp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      } else {
        for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
          SlotState *sl = batch_slots[bi];
          const std::uint32_t sp = static_cast<std::uint32_t>(slot_start_pos[bi]);
          const std::uint32_t row_off = static_cast<std::uint32_t>(bi) * seq_len;
          const NSUInteger q_byte_off =
              static_cast<NSUInteger>(row_off) * nhd * sizeof(float);
          const NSUInteger kv_byte_off =
              static_cast<NSUInteger>(row_off) * hd * sizeof(float);
          const std::uint32_t comp_k = slot_comp_k[bi];
          const std::uint32_t max_comp_len = slot_max_comp_len[bi];
          id<MTLBuffer> comp_buf =
              (kv_own >= 0 &&
               sl->compress_kv_cache[static_cast<std::size_t>(kv_own)] != nil)
                  ? sl->compress_kv_cache[static_cast<std::size_t>(kv_own)]
                  : ws_dummy_norm;
          id<MTLBuffer> topk_buf =
              (idx_own >= 0 && comp_k > 0U &&
               ws_shared_topk[static_cast<std::size_t>(idx_own)] != nil)
                  ? ws_shared_topk[static_cast<std::size_t>(idx_own)]
                  : ws_dummy_opt;
          const NSUInteger topk_row_stride =
              static_cast<NSUInteger>(std::max(1, cfg.index_topk));
          const NSUInteger topk_off =
              (idx_own >= 0 && comp_k > 0U)
                  ? static_cast<NSUInteger>(row_off) * topk_row_stride * sizeof(std::int32_t)
                  : 0U;
          const std::uint32_t eff_keys =
              std::min<std::uint32_t>(sp + seq_len, win) + comp_k;
          const bool use_split_kv =
              (seq_len <= 16U) &&
              (eff_keys >= 64U || options.path_overrides.contains("force_csa2_splitkv"));
          const std::uint32_t win_floor =
              (layer_id >= ced_mid_layer()) ? sl->decoder_win_valid_from : 0U;
          if (use_split_kv) {
            const bool use_mqa = use_fast_csa2 && ((n_heads & 3U) == 0U);
            const std::uint32_t num_splits =
                use_mqa ? ((eff_keys >= 256U) ? 16U : 8U)
                        : ((eff_keys >= 512U) ? 16U : ((eff_keys >= 128U) ? 8U : 4U));
            Dsv41Csa2SplitKvParamsHost skp{
                .bsz = 1U,
                .seq_len = seq_len,
                .heads = n_heads,
                .head_dim = hd,
                .rope_dim = rd,
                .win_size = win,
                .start_pos = sp,
                .comp_k = comp_k,
                .max_compress_len = max_comp_len,
                .is_fp4 = use_fp4_compress_kv ? 1U : 0U,
                .record_bytes = compress_record_bytes,
                .disable_sink = 0U,
                .inverse_rope = 1U,
                .num_splits = num_splits,
                .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
                .win_floor_pos = win_floor,
            };
            {
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:use_mqa ? pso_csa2_mqa_splitkv : pso_csa2_splitkv];
              [enc setBuffer:ws_q offset:q_byte_off atIndex:0];
              [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
                     offset:0
                    atIndex:1];
              [enc setBuffer:comp_buf offset:0 atIndex:2];
              [enc setBuffer:topk_buf offset:topk_off atIndex:3];
              [enc setBuffer:ws_kv_chunk offset:kv_byte_off atIndex:4];
              [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:5];
              [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:6];
              [enc setBytes:&skp length:sizeof(skp) atIndex:7];
              if (use_mqa) {
                [enc dispatchThreadgroups:MTLSizeMake(seq_len * (n_heads >> 2U), num_splits, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              } else {
                [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, num_splits, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
              }
            }
            {
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:use_mqa ? pso_csa2_mqa_reduce : pso_csa2_reduce];
              [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:0];
              [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:1];
              set_plane(enc, blk.attn_sink.p0, 2);
              [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                     offset:0
                    atIndex:3];
              [enc setBuffer:ws_attn_out offset:q_byte_off atIndex:4];
              [enc setBytes:&skp length:sizeof(skp) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
          } else {
            const bool use_nax_prefill =
                is_apple10 && use_fast_csa2 && (seq_len > 16U) &&
                ((n_heads & 15U) == 0U) && (rd <= 64U);
            const bool use_nax_k16 = use_nax_prefill && !disable_nax_csa2;
            const bool use_nax_v2_bf16 =
                use_nax_k16 && !disable_csa2_prefill_v2 && !row_exact_mode &&
                !use_fp4_compress_kv && ((n_heads & 15U) == 0U) &&
                (pso_csa2_nax_prefill_v2_bf16 != nil);
            const bool use_nax_v2_fp4 =
                use_nax_k16 && !disable_csa2_prefill_v2 && !row_exact_mode &&
                use_fp4_compress_kv && ((n_heads & 31U) == 0U) &&
                (pso_csa2_nax_prefill_v2_fp4 != nil);
            Dsv41Csa2AttnParamsHost ap{
                .bsz = 1U,
                .seq_len = seq_len,
                .heads = n_heads,
                .head_dim = hd,
                .rope_dim = rd,
                .win_size = win,
                .start_pos = sp,
                .comp_k = comp_k,
                .max_compress_len = max_comp_len,
                .is_fp4 = use_fp4_compress_kv ? 1U : 0U,
                .record_bytes = compress_record_bytes,
                .disable_sink = 0U,
                .inverse_rope = 1U,
                .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
                .win_floor_pos = win_floor,
            };
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            if (use_nax_v2_bf16) {
              [enc setComputePipelineState:pso_csa2_nax_prefill_v2_bf16];
            } else if (use_nax_v2_fp4) {
              [enc setComputePipelineState:pso_csa2_nax_prefill_v2_fp4];
            } else if (use_nax_k16) {
              [enc setComputePipelineState:pso_csa2_nax_prefill_k16];
            } else if (use_nax_prefill) {
              [enc setComputePipelineState:pso_csa2_nax_prefill];
            } else {
              [enc setComputePipelineState:use_fast_csa2 ? pso_csa2_reg_attn : pso_csa2_attn];
            }
            [enc setBuffer:ws_q offset:q_byte_off atIndex:0];
            [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
                   offset:0
                  atIndex:1];
            [enc setBuffer:comp_buf offset:0 atIndex:2];
            set_plane(enc, blk.attn_sink.p0, 3);
            [enc setBuffer:topk_buf offset:topk_off atIndex:4];
            [enc setBuffer:use_yarn ? inv_freq_yarn_buf : inv_freq_std_buf
                   offset:0
                  atIndex:5];
            [enc setBuffer:ws_attn_out offset:q_byte_off atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc setBuffer:ws_kv_chunk offset:kv_byte_off atIndex:8];
            if (use_nax_v2_fp4) {
              [enc dispatchThreadgroups:MTLSizeMake(n_heads >> 5U, seq_len, 1)
                  threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            } else if (use_nax_v2_bf16 || use_nax_k16) {
              [enc dispatchThreadgroups:MTLSizeMake(n_heads >> 4U, seq_len, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (use_nax_prefill) {
              [enc dispatchThreadgroups:MTLSizeMake(seq_len, n_heads >> 4U, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
              [enc dispatchThreadgroups:MTLSizeMake(seq_len * n_heads, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
          }
          // Write only trailing min(seq_len, win) tokens into slot's window_kv_cache ring (race-free)
          {
            const std::uint32_t n_write = std::min(seq_len, win);
            const std::uint32_t t_begin = seq_len - n_write;
            Dsv41WindowKvWriteParamsHost wp{1U, n_write, hd, win, sp + t_begin, hd};
            const std::uint32_t tot = n_write * hd;
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_win_kv_write];
            [enc setBuffer:ws_kv_chunk
                   offset:static_cast<NSUInteger>(row_off + t_begin) * hd * sizeof(float)
                  atIndex:0];
            [enc setBuffer:sl->win_kv_cache[static_cast<std::size_t>(layer_id)]
                   offset:0
                  atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
      }
    }

    // 3. Batched grouped wo_a -> wo_b -> ws_x_sub
    cs.switch_bucket("mla_proj");
    encode_linear(cs, ws_attn_out, blk.wo_a, ws_wo_a_out, total_rows,
                  static_cast<std::uint32_t>(cfg.o_groups));
    encode_linear(cs, ws_wo_a_out, blk.wo_b, ws_x_sub, total_rows);
  }

  void encode_block_moe(ComputeStream &cs, const BlockRefs &blk,
                        std::uint32_t rows, std::uint32_t num_experts,
                        std::uint32_t top_k,
                        const DeferredHcPre *deferred_hc = nullptr,
                        bool defer_shared_add = false,
                        std::uint32_t layer_idx = 0U) const {
    const NSUInteger meta_off = static_cast<NSUInteger>(layer_idx) * 64ULL;
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t inter = static_cast<std::uint32_t>(cfg.moe_intermediate_size);
    const std::uint32_t p_h = align_up(dim, 64U);
    const std::uint32_t p_i = align_up(inter, 64U);

    const bool use_row_exact =
        row_exact_mode ||
        (rows == 1U && mivt_flags.disable_decode) ||
        (rows >= 2U && rows <= 16U && mivt_flags.disable_verify) ||
        (rows >= 17U && mivt_flags.disable_wxa8);

    const std::size_t fmt13_idx =
        static_cast<std::size_t>(blk.experts_w1.mivt_fmt());
    const std::size_t fmt2_idx =
        static_cast<std::size_t>(blk.experts_w2.mivt_fmt());
    const std::uint64_t stride_gu =
        static_cast<std::uint64_t>(inter / 16U) * (p_h / 16U) *
        mivt_words_per_tile(blk.experts_w1.mivt_fmt());
    const std::uint64_t stride_dn =
        static_cast<std::uint64_t>(p_h / 16U) * (inter / 16U) *
        mivt_words_per_tile(blk.experts_w2.mivt_fmt());
    const std::uint32_t inter_blks = p_i / 64U;
    const bool use_gu_v5 =
        !disable_moe_decode_v5 && (fmt13_idx == 2U) && ((inter & 63U) == 0U) &&
        (pso_mivt_dec_gu_v5_t3 != nil);
    const bool use_dn_v5 =
        !disable_moe_decode_v5 && (fmt2_idx == 2U) && (top_k <= 6U) &&
        (p_i >= 256U) && (((p_i / 64U) & 3U) == 0U) &&
        (pso_mivt_dec_dn_v5_t3 != nil);

    std::uint32_t sf_id = 0U;
    if (cfg.scoring_func == "sigmoid") sf_id = 1U;
    else if (cfg.scoring_func == "sqrtsoftplus") sf_id = 2U;

    if (cs.concurrent && rows <= 8U && !use_row_exact &&
        (rows == 1U || !disable_fast_verify) &&
        !blk.ffn_gate.is_mivfp4() && blk.shared_w1.is_mivfp4() &&
        blk.shared_w3.is_mivfp4() && blk.shared_w2.is_mivfp4() &&
        (dim & 63U) == 0U && (p_h & 63U) == 0U) {
      cs.switch_bucket("routed_moe");
      const std::uint32_t bn_inter = (inter >= 65536U) ? 32U : 16U;
      const std::uint32_t padded_inter = align_up(inter, bn_inter);
      const std::uint32_t k_padded_sw1 = static_cast<std::uint32_t>(
          blk.shared_w1.padded_k > 0 ? blk.shared_w1.padded_k : p_h);

      const bool use_moe_v5 =
          (rows == 1U) && !disable_gemv_v5 && !disable_fast_linear &&
          !row_exact_mode && (bn_inter == 16U || bn_inter == 32U) &&
          ((k_padded_sw1 & 63U) == 0U) &&
          (pso_mivfp4_swiglu_v5_coal4_fwht != nil);
      const bool use_shared_w13_v5_m2 =
          (rows == 2U) && !disable_batch_gemv_v5 && !disable_gemv_v5 &&
          !disable_fast_linear && !row_exact_mode &&
          (bn_inter == 16U || bn_inter == 32U) && ((k_padded_sw1 & 63U) == 0U) &&
          (pso_m4_swiglu_v5_coal4_fwht_m2 != nil);
      const bool use_wave_overlap =
          (rows == 1U) && use_moe_v5 && !disable_moe_wave_overlap &&
          !disable_fast_linear && !row_exact_mode && (sf_id != 0U) &&
          (num_experts <= 512U) && (top_k <= 16U) &&
          (pso_moe_gate_v5 != nil) && (pso_mivfp4_gemv_v5_coal8_fwht != nil);

      if (use_wave_overlap) {
        // S6-C-2a-v2 Wave A: ffn_gate || shared_w13 (v5 inline fwht) || mivt_rmsnorm_rht64 || deferred hc_mix
        encode_linear(cs, ws_x_norm, blk.ffn_gate, ws_moe_logits, 1U, 1U, 1.0F,
                      true);
        {
          Dsv41Mivfp4SwigluGemvParamsHost sp{
              inter, dim, k_padded_sw1, bn_inter, padded_inter,
              static_cast<float>(cfg.swiglu_limit)};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_mivfp4_swiglu_v5_coal4_fwht];
          [enc setBuffer:ws_x_norm offset:0 atIndex:0];
          set_plane(enc, blk.shared_w1.p0, 1);
          set_plane(enc, blk.shared_w1.p1, 2);
          set_plane(enc, blk.shared_w3.p0, 3);
          set_plane(enc, blk.shared_w3.p1, 4);
          [enc setBuffer:ws_kva offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((inter + 3U) / 4U, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        {
          MivtRmsRht64ParamsHost rp{1U, dim, p_h, 0U, 1U,
                                    blk.w13_isign_stride_bytes,
                                    static_cast<float>(cfg.rms_norm_eps)};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_mivt_rmsnorm_rht64];
          [enc setBuffer:ws_x_norm offset:0 atIndex:0];
          [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
          set_plane(enc, blk.experts_w1.p2, 2);
          [enc setBuffer:ws_rot_buf offset:0 atIndex:3];
          [enc setBuffer:ws_moe_xsum offset:0 atIndex:4];
          [enc setBytes:&rp length:sizeof(rp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (deferred_hc != nullptr) {
          encode_hc_mix_only(
              cs, *static_cast<const MatWeightRef *>(deferred_hc->fn), 1U,
              false);
        }
        // S6-C-2a-v2 Wave B: moe_gate_v5 || shared_w2 (v5 inline fwht) || deferred hc_sinkhorn
        {
          Dsv41MoeGateParamsHost gp{
              .n = 1U,
              .num_experts = num_experts,
              .top_k = top_k,
              .score_func_id = sf_id,
              .norm_topk_prob = cfg.norm_topk_prob ? 1U : 0U,
              .has_image_mask = 0U,
              .gate_temp = static_cast<float>(cfg.gate_temp),
              .route_scale = static_cast<float>(cfg.routed_scaling_factor),
          };
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
          [enc setComputePipelineState:pso_moe_gate_v5];
          [enc setBuffer:ws_moe_logits offset:0 atIndex:0];
          set_plane(enc, blk.ffn_gate_bias.p0, 1);
          set_plane(enc, blk.ffn_gate_bias_vl.p0, 2);
          [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:4];
          [enc setBuffer:ws_moe_topk_w offset:0 atIndex:5];
          [enc setBytes:&gp length:sizeof(gp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_linear(cs, ws_kva, blk.shared_w2, ws_shared_out, 1U, 1U, 1.0F,
                      false);
        if (deferred_hc != nullptr) {
          encode_hc_sinkhorn_only(
              cs, *static_cast<const MatWeightRef *>(deferred_hc->scale),
              *static_cast<const MatWeightRef *>(deferred_hc->base), 1U, false);
        }
        // S6-C-2a-v2 Wave C: mivt_dec_gu_v3 alone (uncontended DRAM bandwidth)
        {
          MivtDecodeGateUpParamsHost gp{
              .num_active = top_k,
              .nt = inter / 16U,
              .kt = p_h / 16U,
              .kt_groups = p_h / 64U,
              .n_dim = inter,
              .padded_k = p_h,
              .expert_stride_u32 = stride_gu,
              .osign_stride_bytes = inter / 8U,
              .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
              .inter_blocks = inter_blks,
              .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
          };
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
          [enc setComputePipelineState:use_gu_v5 ? pso_mivt_dec_gu_v5_t3
                                                 : pso_mivt_dec_gu_v3[fmt13_idx]];
          set_plane(enc, blk.experts_w1.p0, 0);
          set_plane(enc, blk.experts_w1.p1, 1);
          set_plane(enc, blk.experts_w1.p3, 2);
          set_plane(enc, blk.experts_w3.p0, 3);
          set_plane(enc, blk.experts_w3.p1, 4);
          set_plane(enc, blk.experts_w3.p3, 5);
          set_plane(enc, blk.experts_w2.p2, 6);
          [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
          [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:9];
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:10];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:11];
          [enc setBytes:&gp length:sizeof(gp) atIndex:12];
          [enc dispatchThreadgroups:MTLSizeMake((inter / 64U) * top_k, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(use_gu_v5 ? 128 : 256, 1, 1)];
        }
        // S6-C-2a-v2 Wave D: mivt_dec_dn_v3 alone (ws_shared_out already complete in Wave B)
        {
          MivtDecodeDownParamsHost dp{
              .top_k = top_k,
              .nt = dim / 16U,
              .kt = p_i / 16U,
              .kt_groups = p_i / 64U,
              .n_dim = dim,
              .padded_k = p_i,
              .expert_stride_u32 = stride_dn,
              .osign_stride_bytes = p_h / 8U,
              .mid_xsum_blocks = inter_blks,
              .has_shared = defer_shared_add ? 0U : 1U,
              .has_residual = 0U,
          };
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
          [enc setComputePipelineState:use_dn_v5 ? pso_mivt_dec_dn_v5_t3
                                                 : pso_mivt_dec_dn_v3[fmt2_idx]];
          set_plane(enc, blk.experts_w2.p0, 0);
          set_plane(enc, blk.experts_w2.p1, 1);
          set_plane(enc, blk.experts_w2.p3, 2);
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:5];
          [enc setBuffer:ws_moe_topk_w offset:0 atIndex:6];
          [enc setBuffer:ws_shared_out offset:0 atIndex:7];
          [enc setBuffer:ws_dummy_opt offset:0 atIndex:8];
          [enc setBuffer:ws_x_sub offset:0 atIndex:9];
          [enc setBytes:&dp length:sizeof(dp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(dim / 16U, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(use_dn_v5 ? 96 : 192, 1, 1)];
        }
        return;
      }

      // Wave A: flush ws_x_norm once, then overlap ffn_gate || shared fwht64 || routed rht64 || deferred hc_mix
      encode_linear(cs, ws_x_norm, blk.ffn_gate, ws_moe_logits, rows, 1U, 1.0F,
                    true);
      if (!use_moe_v5 && !use_shared_w13_v5_m2) {
        encode_linear_fwht64_only(cs, ws_x_norm, blk.shared_w1, ws_shared_rot_buf,
                                  rows, false);
      }
      {
        MivtRmsRht64ParamsHost rp{rows, dim, p_h, 0U, 1U,
                                  blk.w13_isign_stride_bytes,
                                  static_cast<float>(cfg.rms_norm_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_mivt_rmsnorm_rht64];
        [enc setBuffer:ws_x_norm offset:0 atIndex:0];
        [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
        set_plane(enc, blk.experts_w1.p2, 2);
        [enc setBuffer:ws_rot_buf offset:0 atIndex:3];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      if (deferred_hc != nullptr) {
        encode_hc_mix_only(
            cs, *static_cast<const MatWeightRef *>(deferred_hc->fn), rows,
            false);
      }

      // Wave B: moe_gate || shared w1+w3 fused SwiGLU || deferred hc_sinkhorn
      {
        Dsv41MoeGateParamsHost gp{
            .n = rows,
            .num_experts = num_experts,
            .top_k = top_k,
            .score_func_id = sf_id,
            .norm_topk_prob = cfg.norm_topk_prob ? 1U : 0U,
            .has_image_mask = 0U,
            .gate_temp = static_cast<float>(cfg.gate_temp),
            .route_scale = static_cast<float>(cfg.routed_scaling_factor),
        };
        const bool use_gate_v5_b =
            !disable_batch_moe_v5 && !disable_fast_linear && !row_exact_mode &&
            (sf_id != 0U) && (num_experts <= 512U) && (top_k <= 16U) &&
            (pso_moe_gate_v5 != nil);
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:use_gate_v5_b ? pso_moe_gate_v5
                                                   : pso_moe_gate];
        [enc setBuffer:ws_moe_logits offset:0 atIndex:0];
        set_plane(enc, blk.ffn_gate_bias.p0, 1);
        set_plane(enc, blk.ffn_gate_bias_vl.p0, 2);
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
        [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:4];
        [enc setBuffer:ws_moe_topk_w offset:0 atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use_gate_v5_b ? 256 : 32, 1, 1)];
      }
      std::uint32_t sw_sk = 1U;
      if (rows == 1U) {
        Dsv41Mivfp4SwigluGemvParamsHost sp{
            inter, dim, k_padded_sw1, bn_inter, padded_inter,
            static_cast<float>(cfg.swiglu_limit)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        if (use_moe_v5) {
          [enc setComputePipelineState:pso_mivfp4_swiglu_v5_coal4_fwht];
          [enc setBuffer:ws_x_norm offset:0 atIndex:0];
          set_plane(enc, blk.shared_w1.p0, 1);
          set_plane(enc, blk.shared_w1.p1, 2);
          set_plane(enc, blk.shared_w3.p0, 3);
          set_plane(enc, blk.shared_w3.p1, 4);
          [enc setBuffer:ws_kva offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((inter + 3U) / 4U, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          const bool use_c16 = !disable_fast_linear && (bn_inter == 16U || bn_inter == 32U);
          [enc setComputePipelineState:use_c16 ? pso_mivfp4_swiglu_gemv_coal16
                                               : pso_mivfp4_swiglu_gemv];
          [enc setBuffer:ws_shared_rot_buf offset:0 atIndex:0];
          set_plane(enc, blk.shared_w1.p0, 1);
          set_plane(enc, blk.shared_w1.p1, 2);
          set_plane(enc, blk.shared_w3.p0, 3);
          set_plane(enc, blk.shared_w3.p1, 4);
          [enc setBuffer:ws_kva offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(use_c16 ? (inter + 15U) / 16U
                                                        : (inter + 3U) / 4U,
                                                1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else if (use_shared_w13_v5_m2) {
        Dsv41Mivfp4SwigluSmallMParamsHost sp{
            inter, dim, k_padded_sw1, bn_inter, padded_inter, 2U,
            static_cast<float>(cfg.swiglu_limit)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_m4_swiglu_v5_coal4_fwht_m2];
        [enc setBuffer:ws_x_norm offset:0 atIndex:0];
        set_plane(enc, blk.shared_w1.p0, 1);
        set_plane(enc, blk.shared_w1.p1, 2);
        set_plane(enc, blk.shared_w3.p0, 3);
        set_plane(enc, blk.shared_w3.p1, 4);
        [enc setBuffer:ws_kva offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3U) / 4U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else if (!disable_smallm_nax && !disable_fast_linear &&
                 (bn_inter == 16U || bn_inter == 32U) &&
                 (k_padded_sw1 & 63U) == 0U) {
        const std::uint32_t k_groups = k_padded_sw1 >> 6U;
        sw_sk = (ws_splitk_part != nil && k_groups >= 16U &&
                 static_cast<std::uint64_t>(4U) * rows * inter * sizeof(float) <=
                     kSplitKSliceBudgetBytes)
                    ? 4U
                    : 1U;
        Dsv41Mivfp4SwigluSmallMNaxParamsHost sp{
            inter, dim, k_padded_sw1, bn_inter, padded_inter, rows, sw_sk,
            static_cast<float>(cfg.swiglu_limit)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_mivfp4_swiglu_nax_smallm];
        [enc setBuffer:ws_shared_rot_buf offset:0 atIndex:0];
        set_plane(enc, blk.shared_w1.p0, 1);
        set_plane(enc, blk.shared_w1.p1, 2);
        set_plane(enc, blk.shared_w3.p0, 3);
        set_plane(enc, blk.shared_w3.p1, 4);
        [enc setBuffer:(sw_sk > 1U ? ws_splitk_part : ws_kva)
                offset:0
               atIndex:5];
        [enc setBuffer:ws_splitk_part
                offset:kSplitKSliceBudgetBytes
               atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 15U) / 16U, 1, sw_sk)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        Dsv41Mivfp4SwigluSmallMParamsHost sp{
            inter, dim, k_padded_sw1, bn_inter, padded_inter, rows,
            static_cast<float>(cfg.swiglu_limit)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        const bool use_c16 = !disable_fast_linear && (bn_inter == 16U || bn_inter == 32U);
        [enc setComputePipelineState:use_c16 ? pso_mivfp4_swiglu_smallm_coal16
                                             : pso_mivfp4_swiglu_smallm];
        [enc setBuffer:ws_shared_rot_buf offset:0 atIndex:0];
        set_plane(enc, blk.shared_w1.p0, 1);
        set_plane(enc, blk.shared_w1.p1, 2);
        set_plane(enc, blk.shared_w3.p0, 3);
        set_plane(enc, blk.shared_w3.p1, 4);
        [enc setBuffer:ws_kva offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(use_c16 ? (inter + 15U) / 16U
                                                      : (inter + 3U) / 4U,
                                              1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      if (deferred_hc != nullptr) {
        encode_hc_sinkhorn_only(
            cs, *static_cast<const MatWeightRef *>(deferred_hc->scale),
            *static_cast<const MatWeightRef *>(deferred_hc->base), rows, false);
      }

      if (rows == 1U) {
        // Wave C: mivt_dec_gu || shared_w2 fwht64
        {
          MivtDecodeGateUpParamsHost gp{
              .num_active = top_k,
              .nt = inter / 16U,
              .kt = p_h / 16U,
              .kt_groups = p_h / 64U,
              .n_dim = inter,
              .padded_k = p_h,
              .expert_stride_u32 = stride_gu,
              .osign_stride_bytes = inter / 8U,
              .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
              .inter_blocks = inter_blks,
              .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
          };
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
          [enc setComputePipelineState:use_gu_v5 ? pso_mivt_dec_gu_v5_t3
                                                 : pso_mivt_dec_gu_v3[fmt13_idx]];
          set_plane(enc, blk.experts_w1.p0, 0);
          set_plane(enc, blk.experts_w1.p1, 1);
          set_plane(enc, blk.experts_w1.p3, 2);
          set_plane(enc, blk.experts_w3.p0, 3);
          set_plane(enc, blk.experts_w3.p1, 4);
          set_plane(enc, blk.experts_w3.p3, 5);
          set_plane(enc, blk.experts_w2.p2, 6);
          [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
          [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:9];
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:10];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:11];
          [enc setBytes:&gp length:sizeof(gp) atIndex:12];
          [enc dispatchThreadgroups:MTLSizeMake((inter / 64U) * top_k, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(use_gu_v5 ? 128 : 256, 1, 1)];
        }
        if (!use_moe_v5) {
          encode_linear_fwht64_only(cs, ws_kva, blk.shared_w2, ws_shared_rot_buf,
                                    1U, false);
        }
        // Wave D: shared_w2 || mivt_dec_dn (when defer_shared_add) else sequential
        if (use_moe_v5) {
          encode_linear(cs, ws_kva, blk.shared_w2, ws_shared_out, 1U, 1U, 1.0F,
                        true);
        } else {
          encode_linear_mivfp4_post_fwht(cs, ws_shared_rot_buf, blk.shared_w2,
                                         ws_shared_out, 1U, true);
        }
        {
          MivtDecodeDownParamsHost dp{
              .top_k = top_k,
              .nt = dim / 16U,
              .kt = p_i / 16U,
              .kt_groups = p_i / 64U,
              .n_dim = dim,
              .padded_k = p_i,
              .expert_stride_u32 = stride_dn,
              .osign_stride_bytes = p_h / 8U,
              .mid_xsum_blocks = inter_blks,
              .has_shared = defer_shared_add ? 0U : 1U,
              .has_residual = 0U,
          };
          id<MTLComputeCommandEncoder> enc = cs.next_compute(!defer_shared_add);
          [enc setComputePipelineState:use_dn_v5 ? pso_mivt_dec_dn_v5_t3
                                                 : pso_mivt_dec_dn_v3[fmt2_idx]];
          set_plane(enc, blk.experts_w2.p0, 0);
          set_plane(enc, blk.experts_w2.p1, 1);
          set_plane(enc, blk.experts_w2.p3, 2);
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:5];
          [enc setBuffer:ws_moe_topk_w offset:0 atIndex:6];
          [enc setBuffer:ws_shared_out offset:0 atIndex:7];
          [enc setBuffer:ws_dummy_opt offset:0 atIndex:8];
          [enc setBuffer:ws_x_sub offset:0 atIndex:9];
          [enc setBytes:&dp length:sizeof(dp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(dim / 16U, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(use_dn_v5 ? 96 : 192, 1, 1)];
        }
        return;
      }

      const bool use_shared_w2_v5 =
          !disable_batch_gemv_v5 && !disable_gemv_v5 && !disable_fast_linear &&
          !row_exact_mode && blk.shared_w2.is_mivfp4() && ((p_i & 63U) == 0U) &&
          (dim <= 8192U) && (inter <= 4096U) &&
          ((rows == 2U && pso_m4_v5_coal4_fwht_m2 != nil) ||
           (rows == 3U && pso_m4_v5_coal8_fwht_m3 != nil) ||
           (rows == 4U && pso_m4_v5_coal8_fwht_m4 != nil));
      // rows 2..8: Wave C (verify_bucket[_split] || shared_w2 fwht64 / v5)
      const std::uint32_t gu_gx = p_i / 64U;
      const std::uint32_t dn_gx = p_h / 64U;
      const bool use_v4_ver = !disable_verify_via_decode &&
                              ((p_i & 63U) == 0U) && ((p_h & 63U) == 0U);
      const bool use_split_bkt = use_v4_ver && !disable_bucketize_split;
      const bool use_ver8_v5 =
          !disable_batch_moe_v5 && use_v4_ver && use_split_bkt &&
          (pso_mivt_ver8_v5_gu[fmt13_idx] != nil) &&
          (pso_mivt_ver8_v5_dn[fmt2_idx] != nil);
      {
        Dsv41VerifyBucketParamsHost bp{rows, num_experts, top_k,
                                       use_v4_ver ? 8U : 16U, gu_gx, dn_gx,
                                       use_ver8_v5 ? (p_h / 16U) : 0U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        if (use_split_bkt) {
          [enc setComputePipelineState:pso_verify_bucket_split];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:0];
          [enc setBuffer:ws_moe_topk_w offset:0 atIndex:1];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:2];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:3];
          [enc setBuffer:ws_moe_tail_te offset:0 atIndex:4];
          [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:5];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:6];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:7];
          [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:8];
          [enc setBuffer:ws_moe_ind_meta offset:meta_off atIndex:9];
          [enc setBytes:&bp length:sizeof(bp) atIndex:10];
        } else {
          [enc setComputePipelineState:pso_verify_bucket];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:0];
          [enc setBuffer:ws_moe_topk_w offset:0 atIndex:1];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:2];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:3];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:4];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:5];
          [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:6];
          [enc setBuffer:ws_moe_ind_meta offset:meta_off atIndex:7];
          [enc setBuffer:ws_moe_ind_meta offset:meta_off + 16 atIndex:8];
          [enc setBytes:&bp length:sizeof(bp) atIndex:9];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      if (sw_sk > 1U) {
        encode_splitk_reduce_swiglu(
            cs, ws_splitk_part, 0U, ws_splitk_part, kSplitKSliceBudgetBytes,
            ws_kva, rows * inter, sw_sk, static_cast<float>(cfg.swiglu_limit),
            false);
      } else if (use_shared_w2_v5) {
        encode_linear(cs, ws_kva, blk.shared_w2, ws_shared_out, rows, 1U, 1.0F,
                      false);
      } else {
        encode_linear_fwht64_only(cs, ws_kva, blk.shared_w2, ws_shared_rot_buf,
                                  rows, false);
      }

      // Wave D: ver8[_v4]_gu (+ v4_r1_gu if split) (indirect) || shared_w2
      {
        MivtVerifyGemmParamsHost gp{
            .n = inter,
            .k = dim,
            .padded_k = p_h,
            .n_tiles_n = p_i / 64U,
            .kt_groups = p_h / 64U,
            .expert_stride_u32 = stride_gu,
            .osign_stride_bytes = inter / 8U,
            .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
            .inter_blocks = inter_blks,
            .total_tiles = 0xFFFFFFFFU,
            .has_route_weights = 0U,
            .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
        };
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
          [enc setComputePipelineState:use_ver8_v5
                                           ? pso_mivt_ver8_v5_gu[fmt13_idx]
                                           : (use_v4_ver
                                                  ? pso_mivt_ver8_v4_gu[fmt13_idx]
                                                  : pso_mivt_ver16_gu[fmt13_idx])];
          set_plane(enc, blk.experts_w1.p0, 0);
          set_plane(enc, blk.experts_w1.p1, 1);
          set_plane(enc, blk.experts_w1.p3, 2);
          set_plane(enc, blk.experts_w3.p0, 3);
          set_plane(enc, blk.experts_w3.p1, 4);
          set_plane(enc, blk.experts_w3.p3, 5);
          set_plane(enc, blk.experts_w2.p2, 6);
          [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
          [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:9];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:10];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:11];
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:12];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:13];
          [enc setBytes:&gp length:sizeof(gp) atIndex:14];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:meta_off
                                threadsPerThreadgroup:MTLSizeMake(use_v4_ver ? 256 : 128, 1, 1)];
        }
        if (use_split_bkt) {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false, true);
          [enc setComputePipelineState:pso_mivt_ver_r1_gu[fmt13_idx]];
          set_plane(enc, blk.experts_w1.p0, 0);
          set_plane(enc, blk.experts_w1.p1, 1);
          set_plane(enc, blk.experts_w1.p3, 2);
          set_plane(enc, blk.experts_w3.p0, 3);
          set_plane(enc, blk.experts_w3.p1, 4);
          set_plane(enc, blk.experts_w3.p3, 5);
          set_plane(enc, blk.experts_w2.p2, 6);
          [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
          [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
          [enc setBuffer:ws_moe_tail_te offset:0 atIndex:9];
          [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:10];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:11];
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:12];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:13];
          [enc setBytes:&gp length:sizeof(gp) atIndex:14];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:meta_off + 24
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      if (sw_sk > 1U && use_shared_w2_v5) {
        encode_linear(cs, ws_kva, blk.shared_w2, ws_shared_out, rows, 1U, 1.0F,
                      false);
      } else if (sw_sk > 1U) {
        encode_linear_fwht64_only(cs, ws_kva, blk.shared_w2, ws_shared_rot_buf,
                                  rows, false);
      } else if (!use_shared_w2_v5) {
        encode_linear_mivfp4_post_fwht(cs, ws_shared_rot_buf, blk.shared_w2,
                                       ws_shared_out, rows, false, false);
      }

      // Wave E: ver8[_v4/_v5]_dn (+ v4_r1_dn if split) (indirect) -> Wave F: mivt_reduce_tokens
      {
        MivtVerifyGemmParamsHost dp{
            .n = dim,
            .k = inter,
            .padded_k = p_i,
            .n_tiles_n = p_h / 64U,
            .kt_groups = p_i / 64U,
            .expert_stride_u32 = stride_dn,
            .osign_stride_bytes = p_h / 8U,
            .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
            .inter_blocks = inter_blks,
            .total_tiles = 0xFFFFFFFFU,
            .has_route_weights = 1U,
            .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
        };
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
          [enc setComputePipelineState:use_ver8_v5
                                           ? pso_mivt_ver8_v5_dn[fmt2_idx]
                                           : (use_v4_ver
                                                  ? pso_mivt_ver8_v4_dn[fmt2_idx]
                                                  : pso_mivt_ver16_dn[fmt2_idx])];
          set_plane(enc, blk.experts_w2.p0, 0);
          set_plane(enc, blk.experts_w2.p1, 1);
          set_plane(enc, blk.experts_w2.p3, 2);
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:5];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:6];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:7];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:8];
          [enc setBuffer:ws_moe_exp_out offset:0 atIndex:9];
          [enc setBytes:&dp length:sizeof(dp) atIndex:10];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:use_split_bkt ? (meta_off + 12) : (meta_off + 16)
                                threadsPerThreadgroup:MTLSizeMake(use_ver8_v5 ? 128 : (use_v4_ver ? 256 : 128), 1, 1)];
        }
        if (use_split_bkt) {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false, true);
          [enc setComputePipelineState:pso_mivt_ver_r1_dn[fmt2_idx]];
          set_plane(enc, blk.experts_w2.p0, 0);
          set_plane(enc, blk.experts_w2.p1, 1);
          set_plane(enc, blk.experts_w2.p3, 2);
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:5];
          [enc setBuffer:ws_moe_tail_te offset:0 atIndex:6];
          [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:7];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:8];
          [enc setBuffer:ws_moe_exp_out offset:0 atIndex:9];
          [enc setBytes:&dp length:sizeof(dp) atIndex:10];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:meta_off + 36
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      if (sw_sk > 1U && !use_shared_w2_v5) {
        encode_linear_mivfp4_post_fwht(cs, ws_shared_rot_buf, blk.shared_w2,
                                       ws_shared_out, rows, false, false);
      }
      {
        MivtReduceTokensParamsHost rdp{rows, top_k, dim, 1U, 0U};
        const std::uint32_t tot = rows * dim;
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
        [enc setComputePipelineState:pso_mivt_reduce_tokens];
        [enc setBuffer:ws_moe_exp_out offset:0 atIndex:0];
        [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:1];
        [enc setBuffer:ws_shared_out offset:0 atIndex:2];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
        [enc setBuffer:ws_x_sub offset:0 atIndex:4];
        [enc setBytes:&rdp length:sizeof(rdp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      return;
    }

    // 1. Router gate + topk selection
    cs.switch_bucket("routed_moe");
    encode_linear(cs, ws_x_norm, blk.ffn_gate, ws_moe_logits, rows);
    {
      Dsv41MoeGateParamsHost gp{
          .n = rows,
          .num_experts = num_experts,
          .top_k = top_k,
          .score_func_id = sf_id,
          .norm_topk_prob = cfg.norm_topk_prob ? 1U : 0U,
          .has_image_mask = 0U,
          .gate_temp = static_cast<float>(cfg.gate_temp),
          .route_scale = static_cast<float>(cfg.routed_scaling_factor),
      };
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:pso_moe_gate];
      [enc setBuffer:ws_moe_logits offset:0 atIndex:0];
      set_plane(enc, blk.ffn_gate_bias.p0, 1);
      set_plane(enc, blk.ffn_gate_bias_vl.p0, 2);
      [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
      [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:4];
      [enc setBuffer:ws_moe_topk_w offset:0 atIndex:5];
      [enc setBytes:&gp length:sizeof(gp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // 2. Shared expert (WP2 fused w1+w3+SwiGLU GEMV on M=1 & SmallM 2..8 when MIVFP4)
    cs.switch_bucket("shared_expert");
    if (rows <= 8U && blk.shared_w1.is_mivfp4() && blk.shared_w3.is_mivfp4() &&
        (dim & 63U) == 0U && (p_h & 63U) == 0U) {
      const std::uint32_t k_rot = align_up(dim, 64U);
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_fwht64];
        [enc setBuffer:ws_x_norm offset:0 atIndex:0];
        [enc setBuffer:ws_rot_buf offset:0 atIndex:1];
        [enc setBytes:&k_rot length:sizeof(k_rot) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(k_rot / 64U, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      const std::uint32_t bn = (inter >= 65536U) ? 32U : 16U;
      const std::uint32_t padded_n = align_up(inter, bn);
      const std::uint32_t k_padded = static_cast<std::uint32_t>(
          blk.shared_w1.padded_k > 0 ? blk.shared_w1.padded_k : p_h);
      if (rows == 1U) {
        Dsv41Mivfp4SwigluGemvParamsHost sp{
            inter, dim, k_padded, bn, padded_n,
            static_cast<float>(cfg.swiglu_limit)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        const bool use_c16 = !disable_fast_linear && (bn == 16U || bn == 32U);
        [enc setComputePipelineState:use_c16 ? pso_mivfp4_swiglu_gemv_coal16
                                             : pso_mivfp4_swiglu_gemv];
        [enc setBuffer:ws_rot_buf offset:0 atIndex:0];
        set_plane(enc, blk.shared_w1.p0, 1);
        set_plane(enc, blk.shared_w1.p1, 2);
        set_plane(enc, blk.shared_w3.p0, 3);
        set_plane(enc, blk.shared_w3.p1, 4);
        [enc setBuffer:ws_kva offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(use_c16 ? (inter + 15U) / 16U
                                                      : (inter + 3U) / 4U,
                                              1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else if (!disable_smallm_nax && !disable_fast_linear &&
                 (bn == 16U || bn == 32U) && (k_padded & 63U) == 0U) {
        const std::uint32_t k_groups = k_padded >> 6U;
        const std::uint32_t sw_sk =
            (ws_splitk_part != nil && k_groups >= 16U &&
             static_cast<std::uint64_t>(4U) * rows * inter * sizeof(float) <=
                 kSplitKSliceBudgetBytes)
                ? 4U
                : 1U;
        Dsv41Mivfp4SwigluSmallMNaxParamsHost sp{
            inter, dim, k_padded, bn, padded_n, rows, sw_sk,
            static_cast<float>(cfg.swiglu_limit)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_mivfp4_swiglu_nax_smallm];
        [enc setBuffer:ws_rot_buf offset:0 atIndex:0];
        set_plane(enc, blk.shared_w1.p0, 1);
        set_plane(enc, blk.shared_w1.p1, 2);
        set_plane(enc, blk.shared_w3.p0, 3);
        set_plane(enc, blk.shared_w3.p1, 4);
        [enc setBuffer:(sw_sk > 1U ? ws_splitk_part : ws_kva)
                offset:0
               atIndex:5];
        [enc setBuffer:ws_splitk_part
                offset:kSplitKSliceBudgetBytes
               atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 15U) / 16U, 1, sw_sk)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (sw_sk > 1U) {
          encode_splitk_reduce_swiglu(
              cs, ws_splitk_part, 0U, ws_splitk_part, kSplitKSliceBudgetBytes,
              ws_kva, rows * inter, sw_sk,
              static_cast<float>(cfg.swiglu_limit), true);
        }
      } else {
        Dsv41Mivfp4SwigluSmallMParamsHost sp{
            inter, dim, k_padded, bn, padded_n, rows,
            static_cast<float>(cfg.swiglu_limit)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        const bool use_c16 = !disable_fast_linear && (bn == 16U || bn == 32U);
        [enc setComputePipelineState:use_c16 ? pso_mivfp4_swiglu_smallm_coal16
                                             : pso_mivfp4_swiglu_smallm];
        [enc setBuffer:ws_rot_buf offset:0 atIndex:0];
        set_plane(enc, blk.shared_w1.p0, 1);
        set_plane(enc, blk.shared_w1.p1, 2);
        set_plane(enc, blk.shared_w3.p0, 3);
        set_plane(enc, blk.shared_w3.p1, 4);
        [enc setBuffer:ws_kva offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(use_c16 ? (inter + 15U) / 16U
                                                      : (inter + 3U) / 4U,
                                              1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      encode_linear(cs, ws_kva, blk.shared_w2, ws_shared_out, rows);
    } else {
      encode_linear(cs, ws_x_norm, blk.shared_w1, ws_gate_buf, rows);
      encode_linear(cs, ws_x_norm, blk.shared_w3, ws_up_buf, rows);
      {
        Dsv41SwigluParamsHost sp{rows, inter, 0U,
                                 static_cast<float>(cfg.swiglu_limit)};
        const std::uint32_t tot = rows * inter;
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_clamped_swiglu];
        [enc setBuffer:ws_gate_buf offset:0 atIndex:0];
        [enc setBuffer:ws_up_buf offset:0 atIndex:1];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:2];
        [enc setBuffer:ws_kva offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      encode_linear(cs, ws_kva, blk.shared_w2, ws_shared_out, rows);
    }

    // 3. Routed MoE: RowExactPortableV1 / OMLX_M5_DISABLE_MIVT_* rollback OR
    //    M=1 decode_v3 vs M=2..8 v4_bm8 vs M=9..16 verify_nax bm16 vs M>=17 wxa8
    cs.switch_bucket("routed_moe");

    if (use_row_exact) {
      {
        MivtRmsRht64ParamsHost rp{rows, dim, p_h, 0U, 1U,
                                  blk.w13_isign_stride_bytes,
                                  static_cast<float>(cfg.rms_norm_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_mivt_rmsnorm_rht64];
        [enc setBuffer:ws_x_norm offset:0 atIndex:0];
        [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
        set_plane(enc, blk.experts_w1.p2, 2);
        [enc setBuffer:ws_rot_buf offset:0 atIndex:3];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      {
        Dsv41MivtRowExactGateUpParamsHost gp{
            .rows = rows,
            .top_k = top_k,
            .nt = inter / 16U,
            .kt_groups = p_h / 64U,
            .n_dim = inter,
            .padded_k = p_h,
            .expert_stride_u32 = stride_gu,
            .osign_stride_bytes = inter / 8U,
            .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
            .inter_blocks = inter_blks,
            .fmt13_id = static_cast<std::uint32_t>(fmt13_idx),
            .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_mivt_row_exact_gu];
        set_plane(enc, blk.experts_w1.p0, 0);
        set_plane(enc, blk.experts_w1.p1, 1);
        set_plane(enc, blk.experts_w1.p3, 2);
        set_plane(enc, blk.experts_w3.p0, 3);
        set_plane(enc, blk.experts_w3.p1, 4);
        set_plane(enc, blk.experts_w3.p3, 5);
        set_plane(enc, blk.experts_w2.p2, 6);
        [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
        [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:9];
        [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:10];
        [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:11];
        [enc setBytes:&gp length:sizeof(gp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(inter_blks, rows * top_k, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      {
        Dsv41MivtRowExactDownParamsHost dp{
            .rows = rows,
            .top_k = top_k,
            .nt = dim / 16U,
            .kt_groups = p_i / 64U,
            .n_dim = dim,
            .padded_k = p_i,
            .expert_stride_u32 = stride_dn,
            .osign_stride_bytes = p_h / 8U,
            .mid_xsum_blocks = inter_blks,
            .fmt2_id = static_cast<std::uint32_t>(fmt2_idx),
            .has_shared = 1U,
            .has_residual = 0U,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_mivt_row_exact_dn];
        set_plane(enc, blk.experts_w2.p0, 0);
        set_plane(enc, blk.experts_w2.p1, 1);
        set_plane(enc, blk.experts_w2.p3, 2);
        [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
        [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
        [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:5];
        [enc setBuffer:ws_moe_topk_w offset:0 atIndex:6];
        [enc setBuffer:ws_shared_out offset:0 atIndex:7];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:8];
        [enc setBuffer:ws_x_sub offset:0 atIndex:9];
        [enc setBytes:&dp length:sizeof(dp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(dim / 16U, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      return;
    }

    if (rows == 1U) {
      {
        MivtRmsRht64ParamsHost rp{1U, dim, p_h, 0U, 1U,
                                  blk.w13_isign_stride_bytes,
                                  static_cast<float>(cfg.rms_norm_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_mivt_rmsnorm_rht64];
        [enc setBuffer:ws_x_norm offset:0 atIndex:0];
        [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
        set_plane(enc, blk.experts_w1.p2, 2);
        [enc setBuffer:ws_rot_buf offset:0 atIndex:3];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      {
        MivtDecodeGateUpParamsHost gp{
            .num_active = top_k,
            .nt = inter / 16U,
            .kt = p_h / 16U,
            .kt_groups = p_h / 64U,
            .n_dim = inter,
            .padded_k = p_h,
            .expert_stride_u32 = stride_gu,
            .osign_stride_bytes = inter / 8U,
            .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
            .inter_blocks = inter_blks,
            .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:use_gu_v5 ? pso_mivt_dec_gu_v5_t3
                                               : pso_mivt_dec_gu_v3[fmt13_idx]];
        set_plane(enc, blk.experts_w1.p0, 0);
        set_plane(enc, blk.experts_w1.p1, 1);
        set_plane(enc, blk.experts_w1.p3, 2);
        set_plane(enc, blk.experts_w3.p0, 3);
        set_plane(enc, blk.experts_w3.p1, 4);
        set_plane(enc, blk.experts_w3.p3, 5);
        set_plane(enc, blk.experts_w2.p2, 6);
        [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
        [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:9];
        [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:10];
        [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:11];
        [enc setBytes:&gp length:sizeof(gp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((inter / 64U) * top_k, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use_gu_v5 ? 128 : 256, 1, 1)];
      }
      {
        MivtDecodeDownParamsHost dp{
            .top_k = top_k,
            .nt = dim / 16U,
            .kt = p_i / 16U,
            .kt_groups = p_i / 64U,
            .n_dim = dim,
            .padded_k = p_i,
            .expert_stride_u32 = stride_dn,
            .osign_stride_bytes = p_h / 8U,
            .mid_xsum_blocks = inter_blks,
            .has_shared = 1U,
            .has_residual = 0U,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:use_dn_v5 ? pso_mivt_dec_dn_v5_t3
                                               : pso_mivt_dec_dn_v3[fmt2_idx]];
        set_plane(enc, blk.experts_w2.p0, 0);
        set_plane(enc, blk.experts_w2.p1, 1);
        set_plane(enc, blk.experts_w2.p3, 2);
        [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
        [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
        [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:5];
        [enc setBuffer:ws_moe_topk_w offset:0 atIndex:6];
        [enc setBuffer:ws_shared_out offset:0 atIndex:7];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:8];
        [enc setBuffer:ws_x_sub offset:0 atIndex:9];
        [enc setBytes:&dp length:sizeof(dp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(dim / 16U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use_dn_v5 ? 96 : 192, 1, 1)];
      }
      return;
    }

    if (rows <= 16U) {
      const std::uint32_t gu_gx = p_i / 64U;
      const std::uint32_t dn_gx = p_h / 64U;
      const bool use_v4_ver = (rows <= 8U) && !disable_fast_verify &&
                              !disable_verify_via_decode &&
                              ((p_i & 63U) == 0U) && ((p_h & 63U) == 0U);
      const bool use_split_bkt = use_v4_ver && !disable_bucketize_split;
      const std::uint32_t bm = use_v4_ver ? 8U : 16U;
      {
        Dsv41VerifyBucketParamsHost bp{rows, num_experts, top_k, bm, gu_gx, dn_gx, 0U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        if (use_split_bkt) {
          [enc setComputePipelineState:pso_verify_bucket_split];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:0];
          [enc setBuffer:ws_moe_topk_w offset:0 atIndex:1];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:2];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:3];
          [enc setBuffer:ws_moe_tail_te offset:0 atIndex:4];
          [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:5];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:6];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:7];
          [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:8];
          [enc setBuffer:ws_moe_ind_meta offset:meta_off atIndex:9];
          [enc setBytes:&bp length:sizeof(bp) atIndex:10];
        } else {
          [enc setComputePipelineState:pso_verify_bucket];
          [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:0];
          [enc setBuffer:ws_moe_topk_w offset:0 atIndex:1];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:2];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:3];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:4];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:5];
          [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:6];
          [enc setBuffer:ws_moe_ind_meta offset:meta_off atIndex:7];
          [enc setBuffer:ws_moe_ind_meta offset:meta_off + 16 atIndex:8];
          [enc setBytes:&bp length:sizeof(bp) atIndex:9];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      {
        MivtRmsRht64ParamsHost rp{rows, dim, p_h, 0U, 1U,
                                  blk.w13_isign_stride_bytes,
                                  static_cast<float>(cfg.rms_norm_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_mivt_rmsnorm_rht64];
        [enc setBuffer:ws_x_norm offset:0 atIndex:0];
        [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
        set_plane(enc, blk.experts_w1.p2, 2);
        [enc setBuffer:ws_rot_buf offset:0 atIndex:3];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      {
        MivtVerifyGemmParamsHost gp{
            .n = inter,
            .k = dim,
            .padded_k = p_h,
            .n_tiles_n = p_i / 64U,
            .kt_groups = p_h / 64U,
            .expert_stride_u32 = stride_gu,
            .osign_stride_bytes = inter / 8U,
            .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
            .inter_blocks = inter_blks,
            .total_tiles = 0xFFFFFFFFU,
            .has_route_weights = 0U,
            .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
        };
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
          [enc setComputePipelineState:use_v4_ver ? pso_mivt_ver8_v4_gu[fmt13_idx]
                                                  : pso_mivt_ver16_gu[fmt13_idx]];
          set_plane(enc, blk.experts_w1.p0, 0);
          set_plane(enc, blk.experts_w1.p1, 1);
          set_plane(enc, blk.experts_w1.p3, 2);
          set_plane(enc, blk.experts_w3.p0, 3);
          set_plane(enc, blk.experts_w3.p1, 4);
          set_plane(enc, blk.experts_w3.p3, 5);
          set_plane(enc, blk.experts_w2.p2, 6);
          [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
          [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:9];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:10];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:11];
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:12];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:13];
          [enc setBytes:&gp length:sizeof(gp) atIndex:14];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:meta_off
                                threadsPerThreadgroup:MTLSizeMake(use_v4_ver ? 256 : 128, 1, 1)];
        }
        if (use_split_bkt) {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false, true);
          [enc setComputePipelineState:pso_mivt_ver_r1_gu[fmt13_idx]];
          set_plane(enc, blk.experts_w1.p0, 0);
          set_plane(enc, blk.experts_w1.p1, 1);
          set_plane(enc, blk.experts_w1.p3, 2);
          set_plane(enc, blk.experts_w3.p0, 3);
          set_plane(enc, blk.experts_w3.p1, 4);
          set_plane(enc, blk.experts_w3.p3, 5);
          set_plane(enc, blk.experts_w2.p2, 6);
          [enc setBuffer:ws_rot_buf offset:0 atIndex:7];
          [enc setBuffer:ws_moe_xsum offset:0 atIndex:8];
          [enc setBuffer:ws_moe_tail_te offset:0 atIndex:9];
          [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:10];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:11];
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:12];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:13];
          [enc setBytes:&gp length:sizeof(gp) atIndex:14];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:meta_off + 24
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      {
        MivtVerifyGemmParamsHost dp{
            .n = dim,
            .k = inter,
            .padded_k = p_i,
            .n_tiles_n = p_h / 64U,
            .kt_groups = p_i / 64U,
            .expert_stride_u32 = stride_dn,
            .osign_stride_bytes = p_h / 8U,
            .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
            .inter_blocks = inter_blks,
            .total_tiles = 0xFFFFFFFFU,
            .has_route_weights = 1U,
            .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
        };
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
          [enc setComputePipelineState:use_v4_ver ? pso_mivt_ver8_v4_dn[fmt2_idx]
                                                  : pso_mivt_ver16_dn[fmt2_idx]];
          set_plane(enc, blk.experts_w2.p0, 0);
          set_plane(enc, blk.experts_w2.p1, 1);
          set_plane(enc, blk.experts_w2.p3, 2);
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:5];
          [enc setBuffer:ws_moe_hot_te offset:0 atIndex:6];
          [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:7];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:8];
          [enc setBuffer:ws_moe_exp_out offset:0 atIndex:9];
          [enc setBytes:&dp length:sizeof(dp) atIndex:10];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:use_split_bkt ? (meta_off + 12) : (meta_off + 16)
                                threadsPerThreadgroup:MTLSizeMake(use_v4_ver ? 256 : 128, 1, 1)];
        }
        if (use_split_bkt) {
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false, true);
          [enc setComputePipelineState:pso_mivt_ver_r1_dn[fmt2_idx]];
          set_plane(enc, blk.experts_w2.p0, 0);
          set_plane(enc, blk.experts_w2.p1, 1);
          set_plane(enc, blk.experts_w2.p3, 2);
          [enc setBuffer:ws_moe_mid_rot offset:0 atIndex:3];
          [enc setBuffer:ws_moe_mid_xsum offset:0 atIndex:4];
          [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:5];
          [enc setBuffer:ws_moe_tail_te offset:0 atIndex:6];
          [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:7];
          [enc setBuffer:ws_moe_tassign offset:0 atIndex:8];
          [enc setBuffer:ws_moe_exp_out offset:0 atIndex:9];
          [enc setBytes:&dp length:sizeof(dp) atIndex:10];
          [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                                 indirectBufferOffset:meta_off + 36
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      {
        MivtReduceTokensParamsHost rdp{rows, top_k, dim, 1U, 0U};
        const std::uint32_t tot = rows * dim;
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_mivt_reduce_tokens];
        [enc setBuffer:ws_moe_exp_out offset:0 atIndex:0];
        [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:1];
        [enc setBuffer:ws_shared_out offset:0 atIndex:2];
        [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
        [enc setBuffer:ws_x_sub offset:0 atIndex:4];
        [enc setBytes:&rdp length:sizeof(rdp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      return;
    }

    // M >= 17: Prefill Hetero W(2.5-3)A8 NAX (BM=64 + BM=16 indirect)
    const std::uint32_t max_assign =
        rows * top_k + 7U * std::min(num_experts, rows * top_k) + 64U;
    const std::uint32_t mp = align_up(rows, 64U);
    const std::uint32_t mid_mp = align_up(max_assign, 64U);
    const std::uint32_t gu_gx = p_i / 64U;
    const std::uint32_t dn_gx = p_h / 64U;
    const bool use_wxa8_v3 =
        !disable_wxa8_v3 && !disable_wxa8_v2 && (rows <= 65534U) &&
        !row_exact_mode && pso_wxa8_bucket_v3 != nil;
    const bool use_wxa8_v2 = !use_wxa8_v3 && !disable_wxa8_v2 && (rows <= 65534U);
    {
      Dsv41WxA8BucketParamsHost bp{
          rows, num_experts, top_k, use_wxa8_v3 ? 32U : 16U,
          hetero_bm_enabled ? 1U : 0U, gu_gx, dn_gx};
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:use_wxa8_v3 ? pso_wxa8_bucket_v3 : pso_wxa8_bucket];
      [enc setBuffer:ws_moe_topk_ids offset:0 atIndex:0];
      [enc setBuffer:ws_moe_topk_w offset:0 atIndex:1];
      [enc setBuffer:ws_moe_hot_te offset:0 atIndex:2];
      [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:3];
      [enc setBuffer:ws_moe_tail_te offset:0 atIndex:4];
      [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:5];
      [enc setBuffer:ws_moe_tassign offset:0 atIndex:6];
      [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:7];
      [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:8];
      [enc setBuffer:ws_moe_ind_meta offset:meta_off atIndex:9];
      [enc setBytes:&bp length:sizeof(bp) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
      MivtRhtToA8ParamsHost rp{rows, dim, p_h, mp, 0U, 1U,
                               blk.w13_isign_stride_bytes,
                               static_cast<float>(cfg.rms_norm_eps)};
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:pso_mivt_rht64_a8];
      [enc setBuffer:ws_x_norm offset:0 atIndex:0];
      [enc setBuffer:ws_dummy_norm offset:0 atIndex:1];
      set_plane(enc, blk.experts_w1.p2, 2);
      [enc setBuffer:ws_a8_qa offset:0 atIndex:3];
      [enc setBuffer:ws_a8_sa offset:0 atIndex:4];
      [enc setBuffer:ws_a8_ra offset:0 atIndex:5];
      [enc setBuffer:ws_moe_xsum offset:0 atIndex:6];
      [enc setBytes:&rp length:sizeof(rp) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    MivtWxA8GemmParamsHost wgu{
        .n = inter,
        .k = dim,
        .padded_k = p_h,
        .mp = mp,
        .mid_mp = mid_mp,
        .n_tiles_n = p_i / 64U,
        .kt_groups = p_h / 64U,
        .expert_stride_u32 = stride_gu,
        .osign_stride_bytes = inter / 8U,
        .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
        .total_tiles = 0xFFFFFFFFU,
        .has_route_weights = 0U,
        .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
    };
    MivtWxA8GemmParamsHost wdn{
        .n = dim,
        .k = inter,
        .padded_k = p_i,
        .mp = mid_mp,
        .mid_mp = 0U,
        .n_tiles_n = p_h / 64U,
        .kt_groups = p_i / 64U,
        .expert_stride_u32 = stride_dn,
        .osign_stride_bytes = p_h / 8U,
        .w2_isign_stride_bytes = blk.w2_isign_stride_bytes,
        .total_tiles = 0xFFFFFFFFU,
        .has_route_weights = 1U,
        .swiglu_limit = static_cast<float>(cfg.swiglu_limit),
    };
    id<MTLComputePipelineState> hot_gu_pso =
        (use_wxa8_v3 ? pso_mivt_wxa8_v3_hot_gu
                     : (use_wxa8_v2 ? pso_mivt_wxa8_v2_hot_gu
                                    : pso_mivt_wxa8_hot_gu))[fmt13_idx];
    id<MTLComputePipelineState> tail_gu_pso =
        (use_wxa8_v3 ? pso_mivt_wxa8_v3_tail_gu
                     : (use_wxa8_v2 ? pso_mivt_wxa8_v2_tail_gu
                                    : pso_mivt_wxa8_tail_gu))[fmt13_idx];
    id<MTLComputePipelineState> hot_dn_pso =
        (use_wxa8_v3 ? pso_mivt_wxa8_v3_hot_dn
                     : (use_wxa8_v2 ? pso_mivt_wxa8_v2_hot_dn
                                    : pso_mivt_wxa8_hot_dn))[fmt2_idx];
    id<MTLComputePipelineState> tail_dn_pso =
        (use_wxa8_v3 ? pso_mivt_wxa8_v3_tail_dn
                     : (use_wxa8_v2 ? pso_mivt_wxa8_v2_tail_dn
                                    : pso_mivt_wxa8_tail_dn))[fmt2_idx];
    if (use_wxa8_v3) {
      // Single concurrent encoder: disjoint hot (BM64 128t) + tail (BM32 64t) overlap!
      cs.end_compute();
      id<MTLComputeCommandEncoder> enc =
          [cs.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      [enc setComputePipelineState:hot_gu_pso];
      [enc setBuffer:ws_a8_qa offset:0 atIndex:0];
      [enc setBuffer:ws_a8_sa offset:0 atIndex:1];
      [enc setBuffer:ws_moe_xsum offset:0 atIndex:2];
      set_plane(enc, blk.experts_w1.p0, 3);
      set_plane(enc, blk.experts_w1.p1, 4);
      set_plane(enc, blk.experts_w1.p3, 5);
      set_plane(enc, blk.experts_w3.p0, 6);
      set_plane(enc, blk.experts_w3.p1, 7);
      set_plane(enc, blk.experts_w3.p3, 8);
      set_plane(enc, blk.experts_w2.p2, 9);
      [enc setBuffer:ws_moe_hot_te offset:0 atIndex:10];
      [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:11];
      [enc setBuffer:ws_moe_tassign offset:0 atIndex:12];
      [enc setBuffer:ws_moe_mid_qa offset:0 atIndex:13];
      [enc setBuffer:ws_moe_mid_sa offset:0 atIndex:14];
      [enc setBuffer:ws_moe_mid_ra offset:0 atIndex:15];
      [enc setBytes:&wgu length:sizeof(wgu) atIndex:16];
      [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                             indirectBufferOffset:meta_off
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      if (hetero_bm_enabled) {
        [enc setComputePipelineState:tail_gu_pso];
        [enc setBuffer:ws_moe_tail_te offset:0 atIndex:10];
        [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                               indirectBufferOffset:meta_off + 24
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:hot_dn_pso];
      [enc setBuffer:ws_moe_mid_qa offset:0 atIndex:0];
      [enc setBuffer:ws_moe_mid_sa offset:0 atIndex:1];
      [enc setBuffer:ws_moe_mid_ra offset:0 atIndex:2];
      [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:3];
      set_plane(enc, blk.experts_w2.p0, 4);
      set_plane(enc, blk.experts_w2.p1, 5);
      set_plane(enc, blk.experts_w2.p3, 6);
      [enc setBuffer:ws_moe_hot_te offset:0 atIndex:7];
      [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:8];
      [enc setBuffer:ws_moe_exp_out offset:0 atIndex:9];
      [enc setBytes:&wdn length:sizeof(wdn) atIndex:10];
      [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                             indirectBufferOffset:meta_off + 12
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      if (hetero_bm_enabled) {
        [enc setComputePipelineState:tail_dn_pso];
        [enc setBuffer:ws_moe_tail_te offset:0 atIndex:7];
        [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                               indirectBufferOffset:meta_off + 36
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
      [enc endEncoding];
    } else {
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
        [enc setComputePipelineState:hot_gu_pso];
        [enc setBuffer:ws_a8_qa offset:0 atIndex:0];
        [enc setBuffer:ws_a8_sa offset:0 atIndex:1];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:2];
        set_plane(enc, blk.experts_w1.p0, 3);
        set_plane(enc, blk.experts_w1.p1, 4);
        set_plane(enc, blk.experts_w1.p3, 5);
        set_plane(enc, blk.experts_w3.p0, 6);
        set_plane(enc, blk.experts_w3.p1, 7);
        set_plane(enc, blk.experts_w3.p3, 8);
        set_plane(enc, blk.experts_w2.p2, 9);
        [enc setBuffer:ws_moe_hot_te offset:0 atIndex:10];
        [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:11];
        [enc setBuffer:ws_moe_tassign offset:0 atIndex:12];
        [enc setBuffer:ws_moe_mid_qa offset:0 atIndex:13];
        [enc setBuffer:ws_moe_mid_sa offset:0 atIndex:14];
        [enc setBuffer:ws_moe_mid_ra offset:0 atIndex:15];
        [enc setBytes:&wgu length:sizeof(wgu) atIndex:16];
        [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                               indirectBufferOffset:meta_off
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      if (hetero_bm_enabled) {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
        [enc setComputePipelineState:tail_gu_pso];
        [enc setBuffer:ws_a8_qa offset:0 atIndex:0];
        [enc setBuffer:ws_a8_sa offset:0 atIndex:1];
        [enc setBuffer:ws_moe_xsum offset:0 atIndex:2];
        set_plane(enc, blk.experts_w1.p0, 3);
        set_plane(enc, blk.experts_w1.p1, 4);
        set_plane(enc, blk.experts_w1.p3, 5);
        set_plane(enc, blk.experts_w3.p0, 6);
        set_plane(enc, blk.experts_w3.p1, 7);
        set_plane(enc, blk.experts_w3.p3, 8);
        set_plane(enc, blk.experts_w2.p2, 9);
        [enc setBuffer:ws_moe_tail_te offset:0 atIndex:10];
        [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:11];
        [enc setBuffer:ws_moe_tassign offset:0 atIndex:12];
        [enc setBuffer:ws_moe_mid_qa offset:0 atIndex:13];
        [enc setBuffer:ws_moe_mid_sa offset:0 atIndex:14];
        [enc setBuffer:ws_moe_mid_ra offset:0 atIndex:15];
        [enc setBytes:&wgu length:sizeof(wgu) atIndex:16];
        [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                               indirectBufferOffset:meta_off + 24
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
        [enc setComputePipelineState:hot_dn_pso];
        [enc setBuffer:ws_moe_mid_qa offset:0 atIndex:0];
        [enc setBuffer:ws_moe_mid_sa offset:0 atIndex:1];
        [enc setBuffer:ws_moe_mid_ra offset:0 atIndex:2];
        [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:3];
        set_plane(enc, blk.experts_w2.p0, 4);
        set_plane(enc, blk.experts_w2.p1, 5);
        set_plane(enc, blk.experts_w2.p3, 6);
        [enc setBuffer:ws_moe_hot_te offset:0 atIndex:7];
        [enc setBuffer:ws_moe_hot_vr offset:0 atIndex:8];
        [enc setBuffer:ws_moe_exp_out offset:0 atIndex:9];
        [enc setBytes:&wdn length:sizeof(wdn) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                               indirectBufferOffset:meta_off + 12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      if (hetero_bm_enabled) {
        id<MTLComputeCommandEncoder> enc = cs.next_compute(true, true);
        [enc setComputePipelineState:tail_dn_pso];
        [enc setBuffer:ws_moe_mid_qa offset:0 atIndex:0];
        [enc setBuffer:ws_moe_mid_sa offset:0 atIndex:1];
        [enc setBuffer:ws_moe_mid_ra offset:0 atIndex:2];
        [enc setBuffer:ws_moe_sorted_rw offset:0 atIndex:3];
        set_plane(enc, blk.experts_w2.p0, 4);
        set_plane(enc, blk.experts_w2.p1, 5);
        set_plane(enc, blk.experts_w2.p3, 6);
        [enc setBuffer:ws_moe_tail_te offset:0 atIndex:7];
        [enc setBuffer:ws_moe_tail_vr offset:0 atIndex:8];
        [enc setBuffer:ws_moe_exp_out offset:0 atIndex:9];
        [enc setBytes:&wdn length:sizeof(wdn) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:ws_moe_ind_meta
                               indirectBufferOffset:meta_off + 36
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }
    {
      MivtReduceTokensParamsHost rdp{rows, top_k, dim, 1U, 0U};
      const std::uint32_t tot = rows * dim;
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:pso_mivt_reduce_tokens];
      [enc setBuffer:ws_moe_exp_out offset:0 atIndex:0];
      [enc setBuffer:ws_moe_assign_pos offset:0 atIndex:1];
      [enc setBuffer:ws_shared_out offset:0 atIndex:2];
      [enc setBuffer:ws_dummy_opt offset:0 atIndex:3];
      [enc setBuffer:ws_x_sub offset:0 atIndex:4];
      [enc setBytes:&rdp length:sizeof(rdp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  // Compute exact Engram hash row IDs on CPU for async NVMe staging
  std::vector<std::vector<std::int64_t>> prepare_engram_hashes(
      std::span<SlotState *const> batch_slots,
      std::span<const std::int32_t> batch_tokens,
      std::span<const std::int32_t> slot_start_pos, std::uint32_t seq_len) {
    const std::size_t n_el = cfg.engram_layer_ids.size();
    const std::size_t max_ng = static_cast<std::size_t>(cfg.engram_max_ngram_size);
    const std::size_t nh = static_cast<std::size_t>(hash_table.n_hash_cols);
    const std::size_t n_heads = static_cast<std::size_t>(cfg.engram_n_heads);
    std::vector<std::vector<std::int64_t>> layer_rows(n_el);
    const std::size_t total_rows = batch_slots.size() * seq_len;
    for (std::size_t li = 0; li < n_el; ++li) {
      layer_rows[li].resize(total_rows * nh);
    }
    std::vector<std::int64_t> shifted(max_ng);
    for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
      SlotState *sl = batch_slots[bi];
      const std::int32_t sp = slot_start_pos[bi];
      for (std::uint32_t t = 0; t < seq_len; ++t) {
        const std::int32_t tid =
            batch_tokens[bi * seq_len + t];
        const std::int32_t pos = sp + static_cast<std::int32_t>(t);
        if (pos < 0 || static_cast<std::size_t>(pos) >= sl->engram_token_cache.size()) {
          throw std::out_of_range(
              "DeepSeekV41Backend engram_token_cache overflow: pos=" +
              std::to_string(pos) + " size=" +
              std::to_string(sl->engram_token_cache.size()));
        }
        std::int64_t mapped =
            (tid >= 0 && static_cast<std::size_t>(tid) < hash_table.token_map.size())
                ? hash_table.token_map[static_cast<std::size_t>(tid)]
                : hash_table.pad_id;
        sl->engram_token_cache[static_cast<std::size_t>(pos)] = mapped;

        bool blocked = false;
        for (std::size_t sh = 0; sh < max_ng; ++sh) {
          const std::int32_t p = std::max(0, pos - static_cast<std::int32_t>(sh));
          const std::int64_t src =
              sl->engram_token_cache[static_cast<std::size_t>(p)];
          if (pos < static_cast<std::int32_t>(sh) || src < 0) {
            blocked = true;
          }
          shifted[sh] = blocked ? hash_table.pad_id : src;
        }
        const std::size_t out_r = bi * seq_len + t;
        for (std::size_t li = 0; li < n_el; ++li) {
          std::int64_t rolling =
              shifted[0] * hash_table.multipliers[li * max_ng];
          for (std::size_t i = 1; i < max_ng; ++i) {
            rolling ^= shifted[i] * hash_table.multipliers[li * max_ng + i];
            for (std::size_t hi = 0; hi < n_heads; ++hi) {
              const std::size_t col = (i - 1) * n_heads + hi;
              const std::int64_t mod = hash_table.primes[li * nh + col];
              const std::int64_t off = hash_table.offsets[li * nh + col];
              std::int64_t rem = rolling % mod;
              if (rem < 0) rem += mod;
              layer_rows[li][out_r * nh + col] = rem + off;
            }
          }
        }
      }
    }
    return layer_rows;
  }

  // Stage S6-A: Exact CED Prefill helpers (`#6467` semantics).
  [[nodiscard]] std::int32_t ced_mid_layer() const noexcept {
    return cfg.num_hidden_layers / 2;
  }

  [[nodiscard]] std::uint32_t ced_tail_len() const noexcept {
    const std::int32_t mid = ced_mid_layer();
    if (cfg.num_hidden_layers <= mid || cfg.sliding_window < 2) {
      return 0U;
    }
    return static_cast<std::uint32_t>(
        (cfg.num_hidden_layers - mid) * (cfg.sliding_window - 1) + 1);
  }

  [[nodiscard]] bool can_ced_prefill() const noexcept {
    if (disable_ced_prefill || cfg.num_hidden_layers < 2 ||
        (cfg.num_hidden_layers % 2 != 0) || cfg.sliding_window < 2) {
      return false;
    }
    if (probe_dump != nullptr && probe_dump->active) {
      return false;
    }
    if (cfg.compress_ratios.size() <
        static_cast<std::size_t>(cfg.num_hidden_layers)) {
      return false;
    }
    const std::int32_t mid = ced_mid_layer();
    const auto &mid_blk = layers[static_cast<std::size_t>(mid)];
    if (!mid_blk.has_compressor || !mid_blk.has_indexer ||
        !mid_blk.has_indexer_k ||
        cfg.compress_ratios[static_cast<std::size_t>(mid)] != 1) {
      return false;
    }
    for (std::int32_t eid : cfg.engram_layer_ids) {
      if (eid >= mid) return false;
    }
    for (std::int32_t tid : cfg.dspark_target_layer_ids) {
      if (tid < mid) return false;
    }
    for (std::int32_t l = mid + 1; l < cfg.num_hidden_layers; ++l) {
      const auto &lb = layers[static_cast<std::size_t>(l)];
      if (cfg.compress_ratios[static_cast<std::size_t>(l)] != 1 ||
          lb.has_compressor || lb.has_indexer_k) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] std::uint32_t expected_ced_ver_tag() const noexcept {
    return 0x00020000U | (can_ced_prefill() ? (ced_tail_len() & 0xFFFFU) : 0U);
  }

  struct CedChunkPlan {
    std::uint32_t cur_len = 0U;
    bool encoder_only = false;
  };

  [[nodiscard]] CedChunkPlan plan_ced_chunk(std::size_t off, std::size_t span_end,
                                            std::size_t chunk_sz,
                                            bool allow_ced) const noexcept {
    const std::size_t rem = (span_end > off) ? (span_end - off) : 0U;
    if (rem == 0U) {
      return {0U, false};
    }
    if (!allow_ced || !can_ced_prefill()) {
      return {static_cast<std::uint32_t>(std::min(chunk_sz, rem)), false};
    }
    const std::size_t tail = static_cast<std::size_t>(ced_tail_len());
    const std::size_t tail_start = (span_end > tail) ? (span_end - tail) : 0U;
    if (off < tail_start) {
      const std::uint32_t cur = static_cast<std::uint32_t>(
          std::min<std::size_t>(chunk_sz, tail_start - off));
      return {cur, true};
    }
    return {static_cast<std::uint32_t>(std::min(chunk_sz, rem)), false};
  }

  void encode_midpoint_compressor_and_indexer_k(ComputeStream &cs,
                                                std::int32_t layer_id,
                                                const BlockRefs &blk,
                                                std::uint32_t seq_len,
                                                SlotState *sl,
                                                std::uint32_t sp) {
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::int32_t ratio =
        (layer_id < static_cast<std::int32_t>(cfg.compress_ratios.size()))
            ? cfg.compress_ratios[static_cast<std::size_t>(layer_id)]
            : 0;
    if (ratio <= 0 || !blk.has_compressor) {
      return;
    }
    cs.switch_bucket("mla_proj");
    encode_indexer_bf16_linear(cs, ws_x_norm, blk.comp_wkv, ws_c_kv, seq_len);
    if (ratio > 1) {
      encode_indexer_bf16_linear(cs, ws_x_norm, blk.comp_wgate, ws_c_sc, seq_len);
    }

    cs.switch_bucket("indexer");
    const std::uint32_t total_compress_len =
        (sp + seq_len) / static_cast<std::uint32_t>(ratio);
    const std::uint32_t prev_compress_len =
        sp / static_cast<std::uint32_t>(ratio);
    const std::uint32_t new_latents = total_compress_len - prev_compress_len;
    const std::uint32_t max_comp_len =
        max_context / static_cast<std::uint32_t>(ratio);

    if (ratio == 1) {
      Dsv41RmsNormParamsHost rnp{seq_len, hd, 0U,
                                 static_cast<float>(cfg.rms_norm_eps)};
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:pso_rmsnorm];
      [enc setBuffer:ws_c_kv offset:0 atIndex:0];
      set_plane(enc, blk.comp_norm.p0, 1);
      [enc setBuffer:ws_latents offset:0 atIndex:2];
      [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
      [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      encode_comp_pool_r2(
          cs, ws_c_kv, 0U, ws_c_sc, 0U, blk.comp_norm.p0,
          sl->comp_kv_state[static_cast<std::size_t>(layer_id)],
          sl->comp_sc_state[static_cast<std::size_t>(layer_id)], ws_kva, 0U,
          seq_len, hd, static_cast<std::uint32_t>(ratio), sp, new_latents);
      if (new_latents > 0U) {
        Dsv41RmsNormParamsHost rnp{new_latents, hd, 0U,
                                   static_cast<float>(cfg.rms_norm_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:ws_kva offset:0 atIndex:0];
        set_plane(enc, blk.comp_norm.p0, 1);
        [enc setBuffer:ws_latents offset:0 atIndex:2];
        [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
        [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(new_latents, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }

    if (blk.has_indexer && blk.has_indexer_k && new_latents > 0U) {
      const std::uint32_t ihd = static_cast<std::uint32_t>(cfg.index_head_dim);
      encode_indexer_bf16_linear(cs, ws_latents, blk.idx_wk, ws_qa, new_latents);
      {
        Dsv41RmsNormParamsHost rnp{new_latents, ihd, 0U,
                                   static_cast<float>(cfg.rms_norm_eps)};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:ws_qa offset:0 atIndex:0];
        set_plane(enc, blk.idx_k_norm.p0, 1);
        [enc setBuffer:ws_idx_k offset:0 atIndex:2];
        [enc setBuffer:ws_tmp_bf16 offset:0 atIndex:3];
        [enc setBytes:&rnp length:sizeof(rnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(new_latents, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      std::vector<std::int32_t> kpos(new_latents);
      for (std::uint32_t j = 0; j < new_latents; ++j) {
        kpos[j] = static_cast<std::int32_t>((prev_compress_len + j) *
                                            static_cast<std::uint32_t>(ratio));
      }
      const NSUInteger kpos_off = append_pos_slice(kpos);
      encode_rope(cs, ws_idx_k, true, 1U, new_latents, 1U, ihd, 0U, false,
                  ws_pos_buf, kpos_off);
      encode_fp4_act_quant(cs, ws_idx_k, new_latents * ihd);
      {
        Dsv41IndexerKStoreParamsHost ikp{
            1U, new_latents, ihd, prev_compress_len, max_comp_len};
        const std::uint32_t tot = new_latents * ihd;
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_idx_k_store];
        [enc setBuffer:ws_idx_k offset:0 atIndex:0];
        [enc setBuffer:sl->index_k_cache[static_cast<std::size_t>(layer_id)]
               offset:0
              atIndex:1];
        [enc setBytes:&ikp length:sizeof(ikp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    }

    if (new_latents > 0U) {
      std::vector<std::int32_t> kpos(new_latents);
      for (std::uint32_t j = 0; j < new_latents; ++j) {
        kpos[j] = static_cast<std::int32_t>((prev_compress_len + j) *
                                            static_cast<std::uint32_t>(ratio));
      }
      const NSUInteger kpos_off = append_pos_slice(kpos);
      encode_rope(cs, ws_latents, true, 1U, new_latents, 1U, hd, 0U, false,
                  ws_pos_buf, kpos_off);
      Dsv41CompressKvStoreParamsHost ckp{
          1U,
          new_latents,
          hd,
          prev_compress_len,
          max_comp_len,
          use_fp4_compress_kv ? 1U : 0U,
          compress_record_bytes,
      };
      const std::uint32_t tot =
          use_fp4_compress_kv ? (new_latents * (hd / 16U))
                              : (new_latents * hd);
      id<MTLComputeCommandEncoder> enc = cs.next_compute();
      [enc setComputePipelineState:pso_comp_kv_store];
      [enc setBuffer:ws_latents offset:0 atIndex:0];
      [enc setBuffer:sl->compress_kv_cache[static_cast<std::size_t>(layer_id)]
             offset:0
            atIndex:1];
      [enc setBytes:&ckp length:sizeof(ckp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  // Forward pass through 40L Backbone on GPU in ONE MTLCommandBuffer.
  // Supports full_logits (for KL/parity) or last-token/selected-rows logits + DSpark main_hidden.
  ForwardOutputs run_backbone_step(
      std::span<SlotState *const> batch_slots,
      std::span<const std::int32_t> batch_tokens,
      std::span<const std::int32_t> slot_start_pos, std::uint32_t seq_len,
      bool full_logits, bool capture_main_hidden,
      std::span<const std::uint32_t> logit_row_indices = {},
      bool gpu_argmax_only = false, bool skip_cpu_logits_copy = false,
      std::span<const std::int32_t> prefetch_next_tokens = {},
      std::int32_t prefetch_next_start_pos = -1,
      bool encoder_only_ced = false) {
    if (encoder_only_ced) {
      if (batch_slots.size() != 1U || full_logits) {
        throw std::invalid_argument(
            "encoder_only_ced requires single-slot and full_logits=false");
      }
      capture_main_hidden = false;
    }
    for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
      if (slot_start_pos[bi] < 0 ||
          static_cast<std::uint64_t>(slot_start_pos[bi]) + seq_len > max_context) {
        throw std::out_of_range(
            "DeepSeekV41Backend context overflow: start_pos=" +
            std::to_string(slot_start_pos[bi]) + " + seq_len=" +
            std::to_string(seq_len) + " > max_context=" +
            std::to_string(max_context));
      }
    }
    const std::uint32_t rows = static_cast<std::uint32_t>(batch_slots.size()) * seq_len;
    std::int32_t max_end_pos = 0;
    for (std::int32_t sp : slot_start_pos) {
      max_end_pos = std::max(max_end_pos, sp + static_cast<std::int32_t>(seq_len));
    }
    const std::uint32_t max_c = static_cast<std::uint32_t>(
        std::max<std::int32_t>(64, (max_end_pos + 1) + 64));
    const std::uint32_t lrows =
        full_logits ? rows
                    : (logit_row_indices.empty()
                           ? static_cast<std::uint32_t>(batch_slots.size())
                           : static_cast<std::uint32_t>(logit_row_indices.size()));
    allocate_workspace(rows, max_c, lrows);
    pos_buf_cursor = 0U;
    batch_pos_offset_bytes = 0U;
    if (batch_slots.size() > 1U) {
      if (seq_len == 1U) {
        batch_pos_offset_bytes = static_cast<std::uint32_t>(
            append_pos_slice(slot_start_pos));
      } else {
        std::vector<std::int32_t> expanded_pos(rows);
        for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
          for (std::uint32_t t = 0; t < seq_len; ++t) {
            expanded_pos[bi * seq_len + t] =
                slot_start_pos[bi] + static_cast<std::int32_t>(t);
          }
        }
        batch_pos_offset_bytes = static_cast<std::uint32_t>(
            append_pos_slice(expanded_pos));
      }
    }

    std::memcpy([ws_token_ids contents], batch_tokens.data(),
                rows * sizeof(std::int32_t));

    // Async Engram SSD staging overlapped with L0 (or reuse lookahead prefetch)
    std::uint64_t eng_step = 0ULL;
    if (has_engram && engram_bridge != nullptr) {
      bool prefetch_hit = false;
      if (prefetched_engram.valid) {
        if (!disable_engram_overlap && batch_slots.size() == 1U &&
            batch_slots[0] == prefetched_engram.slot &&
            slot_start_pos[0] == prefetched_engram.start_pos &&
            seq_len == prefetched_engram.seq_len &&
            batch_tokens.size() == prefetched_engram.tokens.size() &&
            std::equal(batch_tokens.begin(), batch_tokens.end(),
                       prefetched_engram.tokens.begin())) {
          eng_step = prefetched_engram.step_id;
          prefetched_engram.valid = false;
          prefetched_engram.slot = nullptr;
          prefetched_engram.tokens.clear();
          prefetch_hit = true;
        } else {
          drain_and_clear_engram_prefetch();
        }
      }
      if (!prefetch_hit) {
        eng_step = step_counter++;
        auto row_ids = prepare_engram_hashes(batch_slots, batch_tokens,
                                             slot_start_pos, seq_len);
        if (probe_dump != nullptr && probe_dump->active) {
          const std::uint32_t nh = static_cast<std::uint32_t>(hash_table.n_hash_cols);
          for (std::size_t li = 0; li < cfg.engram_layer_ids.size(); ++li) {
            const std::int32_t lid = cfg.engram_layer_ids[li];
            if (lid == 1 || lid == 14) {
              char nb[64];
              std::snprintf(nb, sizeof(nb), "L%02d_eng_hashes", lid);
              probe_dump->record_cpu(nb, "i64", nh, row_ids[li].data(),
                                     static_cast<std::size_t>(rows) * nh,
                                     sizeof(std::int64_t));
            }
          }
        }
        if (static_cast<std::uint64_t>(rows) *
                static_cast<std::uint64_t>(hash_table.n_hash_cols) >
            engram_max_rows_per_step) {
          throw std::runtime_error(
              "DeepSeek-V4.1 Engram staging overflow: rows*n_hash_cols=" +
              std::to_string(static_cast<std::uint64_t>(rows) *
                             static_cast<std::uint64_t>(hash_table.n_hash_cols)) +
              " exceeds engram_max_rows_per_step=" +
              std::to_string(engram_max_rows_per_step));
        }
        engram_bridge->begin_step_async(eng_step, std::move(row_ids));
      }
    }

    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t n_tgt = static_cast<std::uint32_t>(
        std::max<std::size_t>(1, cfg.dspark_target_layer_ids.size()));

    h_stream_idx = 0;
    bool capture_buckets_ar = false;
    bool capture_buckets_ver = false;
    bool capture_buckets_prefill = false;
    bool capture_buckets_batched = false;
    if (profile_enabled) {
      if (batch_slots.size() == 1U && seq_len == 1U && capture_next_ar_buckets) {
        capture_buckets_ar = true;
        capture_next_ar_buckets = false;
      } else if (batch_slots.size() == 1U && seq_len > 1U && seq_len <= 16U &&
                 capture_next_verify_buckets) {
        capture_buckets_ver = true;
        capture_next_verify_buckets = false;
      } else if (batch_slots.size() == 1U && seq_len > 16U &&
                 capture_next_prefill_buckets) {
        capture_buckets_prefill = true;
        capture_next_prefill_buckets = false;
      } else if (batch_slots.size() > 1U && capture_next_batched_buckets) {
        capture_buckets_batched = true;
        capture_next_batched_buckets = false;
      }
    }
    const bool do_bucket_profile = capture_buckets_ar || capture_buckets_ver ||
                                   capture_buckets_prefill ||
                                   capture_buckets_batched;
    double single_cb_gpu_ms = 0.0;
    std::array<double, kNumBuckets> step_buckets_ms{};
    bool step_use_concurrent = false;
    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (cb == nil) {
        throw std::runtime_error("Failed to create MTLCommandBuffer");
      }
      id<MTLCommandBuffer> first_cb = cb;
      const bool use_concurrent =
          (rows <= 8U) && (batch_slots.size() == 1U || !disable_concurrent_batch) &&
          (probe_dump == nullptr || !probe_dump->active);
      step_use_concurrent = use_concurrent;
      ComputeStream cs{cb, nil, queue, do_bucket_profile, use_concurrent, false, 8, {}};

      auto capture_h_mean = [&](const std::string &name) {
        if (probe_dump == nullptr || !probe_dump->active) return;
        id<MTLBuffer> dst = probe_dump->ensure_gpu(device, name, "f32", rows, dim, sizeof(float));
        Dsv41CollapseRmsParamsHost tp{
            .out_rows = 1U,
            .total_rows = rows,
            .dim = dim,
            .hc_mult = hc,
            .use_row_indices = 0U,
            .eps = 0.0F,
        };
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_dspark_tap_mean];
        [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      };
      auto capture_buf = [&](id<MTLBuffer> src, const std::string &name,
                             const std::string &dtype, std::uint32_t cols,
                             std::size_t elem_sz) {
        if (probe_dump == nullptr || !probe_dump->active) return;
        cs.end_compute();
        id<MTLBuffer> dst = probe_dump->ensure_gpu(device, name, dtype, rows, cols, elem_sz);
        const NSUInteger bytes = static_cast<NSUInteger>(rows) * cols * elem_sz;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
        [bl endEncoding];
      };

      // 1. Embedding -> 4-stream h_stream + initial pre_mix
      if (embed_w.is_q8()) {
        const std::uint32_t pk = static_cast<std::uint32_t>(
            embed_w.padded_k > 0 ? embed_w.padded_k : align_up(dim, 64U));
        Dsv41EmbedParamsHost ep{rows, dim, pk, hc, 1U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_embed_q8];
        set_plane(enc, embed_w.p0, 0);
        set_plane(enc, embed_w.p1, 1);
        set_plane(enc, embed_w.p2, 2);
        [enc setBuffer:ws_token_ids offset:0 atIndex:3];
        [enc setBuffer:cur_h_stream() offset:0 atIndex:4];
        [enc setBuffer:ws_pre_mix offset:0 atIndex:5];
        [enc setBytes:&ep length:sizeof(ep) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else {
        Dsv41EmbedDirectParamsHost ep{rows, dim, hc, embed_w.is_f32() ? 1U : 0U, 1U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute();
        [enc setComputePipelineState:pso_embed_direct];
        set_plane(enc, embed_w.p0, 0);
        [enc setBuffer:ws_token_ids offset:0 atIndex:1];
        [enc setBuffer:cur_h_stream() offset:0 atIndex:2];
        [enc setBuffer:ws_pre_mix offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
      capture_h_mean("embed_mean");

      // 2. 40 Layers (Attention + MoE + Engram + DSpark tap)
      const bool can_fuse_hc =
          !disable_fused_hc && (probe_dump == nullptr || !probe_dump->active) &&
          ((dim & 3U) == 0U) && (dim <= 5120U) && (hc <= 8U);
      const bool can_overlap_hc =
          can_fuse_hc && cs.concurrent && !cs.bucket_capture && (rows <= 8U) &&
          (((hc * dim) & 3U) == 0U) && (((2U + hc) * hc) <= 64U) &&
          (ws_hc_mix_part != nil);
      bool skip_attn_collapse = false;
      bool final_norm_done = false;
      for (std::int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto &blk = layers[static_cast<std::size_t>(l)];
        const bool probe_sub =
            (probe_dump != nullptr && probe_dump->active) &&
            (l == 0 || l == 1 || l == 2 || l == 14 || l == 20);
        char pbuf[64];

        // Engram injection before attention & DSpark tap (model.py order)
        const std::int32_t eng_slot = engram_slot_of_layer[static_cast<std::size_t>(l)];
        if (eng_slot >= 0 && blk.has_engram && has_engram && engram_bridge != nullptr) {
          const std::uint32_t n_cols =
              static_cast<std::uint32_t>(hash_table.n_hash_cols);
          const std::uint32_t ehd = static_cast<std::uint32_t>(cfg.engram_head_dim);
          const std::uint32_t look_rows = rows * n_cols;
          cs.switch_bucket("engram");
          cs.end_compute();
          engram_bridge->encode_wait_and_dequant_into_cb(
              (__bridge void *)cs.cb, eng_step, static_cast<std::size_t>(eng_slot),
              ws_eng_bf16_mb);
          encode_bf16_to_f32(cs, ws_eng_bf16, ws_eng_f32, look_rows * ehd);
          if (probe_sub) {
            std::snprintf(pbuf, sizeof(pbuf), "L%02d_eng_raw", l);
            capture_buf(ws_eng_f32, pbuf, "f32", n_cols * ehd, sizeof(float));
          }
          encode_linear(cs, ws_eng_f32, blk.eng_wkv, ws_eng_kv, rows);
          {
            Dsv41HcPreRmsParamsHost egp{rows, dim, hc, 0U,
                                      static_cast<float>(cfg.rms_norm_eps)};
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_engram_gate_inject];
            [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
            [enc setBuffer:ws_eng_kv offset:0 atIndex:1];
            set_plane(enc, blk.eng_q_w.p0, 2);
            set_plane(enc, blk.eng_k_w.p0, 3);
            [enc setBuffer:ws_dummy_opt offset:0 atIndex:4];
            [enc setBuffer:next_h_stream() offset:0 atIndex:5];
            [enc setBytes:&egp length:sizeof(egp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(rows * hc, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            h_stream_idx ^= 1;
          }
          if (probe_dump != nullptr && probe_dump->active) {
            std::snprintf(pbuf, sizeof(pbuf), "L%02d_after_engram_mean", l);
            capture_h_mean(pbuf);
          }
        }

        if (encoder_only_ced && l == ced_mid_layer()) {
          cs.switch_bucket("hc_rmsnorm");
          if (!skip_attn_collapse) {
            encode_hc_collapse_norm(cs, blk.attn_norm, rows);
          }
          skip_attn_collapse = false;
          encode_midpoint_compressor_and_indexer_k(
              cs, l, blk, seq_len, batch_slots[0],
              static_cast<std::uint32_t>(slot_start_pos[0]));
          break;
        }

        // DSpark hidden tap (mean across hc_mult streams, BEFORE Block l)
        if (capture_main_hidden) {
          cs.switch_bucket("other");
          const auto it = std::find(cfg.dspark_target_layer_ids.begin(),
                                    cfg.dspark_target_layer_ids.end(), l);
          if (it != cfg.dspark_target_layer_ids.end()) {
            const std::uint32_t ti = static_cast<std::uint32_t>(
                it - cfg.dspark_target_layer_ids.begin());
            Dsv41CollapseRmsParamsHost tp{
                .out_rows = n_tgt,
                .total_rows = rows,
                .dim = dim,
                .hc_mult = hc,
                .use_row_indices = ti,
                .eps = 0.0F,
            };
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_dspark_tap_mean];
            [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
            [enc setBuffer:ws_main_hidden offset:0 atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          }
        }

        cs.switch_bucket("hc_rmsnorm");
        if (!skip_attn_collapse) {
          encode_hc_collapse_norm(cs, blk.attn_norm, rows);
        }
        skip_attn_collapse = false;
        if (probe_sub) {
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_attn_xnorm", l);
          capture_buf(ws_x_norm, pbuf, "f32", dim, sizeof(float));
        }
        const DeferredHcPre attn_def{&blk.hc_attn_fn, &blk.hc_attn_scale,
                                     &blk.hc_attn_base};
        if (can_overlap_hc) {
          encode_block_attention(cs, l, blk, rows, batch_slots, slot_start_pos,
                                 seq_len, &attn_def);
        } else {
          encode_hc_pre(cs, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base,
                        blk.attn_norm, rows, /*first_need_barrier=*/skip_attn_collapse);
          encode_block_attention(cs, l, blk, rows, batch_slots, slot_start_pos,
                                 seq_len, nullptr);
        }
        if (probe_sub) {
          const std::uint32_t nh = static_cast<std::uint32_t>(cfg.num_attention_heads);
          const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
          const std::uint32_t oin = static_cast<std::uint32_t>(cfg.o_groups * cfg.o_lora_rank);
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_q_rope", l);
          capture_buf(ws_q, pbuf, "f32", nh * hd, sizeof(float));
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_kv_rope", l);
          capture_buf(ws_kv_chunk, pbuf, "f32", hd, sizeof(float));
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_attn_out", l);
          capture_buf(ws_attn_out, pbuf, "f32", nh * hd, sizeof(float));
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_wo_a_out", l);
          capture_buf(ws_wo_a_out, pbuf, "f32", oin, sizeof(float));
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_attn_res", l);
          capture_buf(ws_x_sub, pbuf, "f32", dim, sizeof(float));
        }
        cs.switch_bucket("hc_rmsnorm");
        if (can_fuse_hc) {
          encode_hc_post_collapse_rmsnorm(cs, ws_x_sub, nil, blk.ffn_norm, rows);
        } else {
          encode_hc_post_safe(cs, ws_x_sub, rows);
          if (probe_dump != nullptr && probe_dump->active) {
            std::snprintf(pbuf, sizeof(pbuf), "L%02d_after_attn_mean", l);
            capture_h_mean(pbuf);
          }
          encode_hc_collapse_norm(cs, blk.ffn_norm, rows);
        }
        if (probe_sub) {
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_moe_xnorm", l);
          capture_buf(ws_x_norm, pbuf, "f32", dim, sizeof(float));
        }
        const bool next_has_engram =
            (l + 1 < cfg.num_hidden_layers) &&
            (engram_slot_of_layer[static_cast<std::size_t>(l + 1)] >= 0 &&
             layers[static_cast<std::size_t>(l + 1)].has_engram && has_engram &&
             engram_bridge != nullptr);
        const bool will_fuse_post_moe_next_layer =
            can_fuse_hc && (l + 1 < cfg.num_hidden_layers) && !next_has_engram;
        const bool will_fuse_post_moe_final =
            can_fuse_hc && (l + 1 == cfg.num_hidden_layers) && full_logits;
        const bool fuse_post_moe =
            will_fuse_post_moe_next_layer || will_fuse_post_moe_final;
        const bool moe_use_row_exact =
            row_exact_mode ||
            (rows == 1U && mivt_flags.disable_decode) ||
            (rows >= 2U && rows <= 16U && mivt_flags.disable_verify) ||
            (rows >= 17U && mivt_flags.disable_wxa8);
        const bool moe_fast_conc =
            cs.concurrent && (rows <= 8U) && !moe_use_row_exact &&
            (rows == 1U || !disable_fast_verify) &&
            !blk.ffn_gate.is_mivfp4() && blk.shared_w1.is_mivfp4() &&
            blk.shared_w3.is_mivfp4() && blk.shared_w2.is_mivfp4() &&
            (dim & 63U) == 0U && (align_up(dim, 64U) & 63U) == 0U;
        const bool defer_shared = fuse_post_moe && moe_fast_conc && (rows == 1U);
        const DeferredHcPre moe_def{&blk.hc_ffn_fn, &blk.hc_ffn_scale,
                                    &blk.hc_ffn_base};
        if (can_overlap_hc && moe_fast_conc) {
          encode_block_moe(cs, blk, rows,
                           static_cast<std::uint32_t>(cfg.n_routed_experts),
                           static_cast<std::uint32_t>(cfg.num_experts_per_tok),
                           &moe_def, defer_shared, static_cast<std::uint32_t>(l));
        } else {
          encode_hc_pre(cs, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                        blk.ffn_norm, rows, /*first_need_barrier=*/can_fuse_hc);
          encode_block_moe(cs, blk, rows,
                           static_cast<std::uint32_t>(cfg.n_routed_experts),
                           static_cast<std::uint32_t>(cfg.num_experts_per_tok),
                           nullptr, defer_shared, static_cast<std::uint32_t>(l));
        }
        if (probe_sub) {
          const std::uint32_t topk = static_cast<std::uint32_t>(cfg.num_experts_per_tok);
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_gate_topk_ids", l);
          capture_buf(ws_moe_topk_ids, pbuf, "i32", topk, sizeof(std::int32_t));
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_gate_topk_w", l);
          capture_buf(ws_moe_topk_w, pbuf, "f32", topk, sizeof(float));
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_shared_out", l);
          capture_buf(ws_shared_out, pbuf, "f32", dim, sizeof(float));
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_moe_y", l);
          capture_buf(ws_x_sub, pbuf, "f32", dim, sizeof(float));
        }
        cs.switch_bucket("hc_rmsnorm");
        if (will_fuse_post_moe_next_layer) {
          encode_hc_post_collapse_rmsnorm(
              cs, ws_x_sub, defer_shared ? ws_shared_out : nil,
              layers[static_cast<std::size_t>(l + 1)].attn_norm, rows);
          skip_attn_collapse = true;
        } else if (will_fuse_post_moe_final) {
          encode_hc_post_collapse_rmsnorm(
              cs, ws_x_sub, defer_shared ? ws_shared_out : nil, final_norm_w,
              rows);
          final_norm_done = true;
        } else {
          encode_hc_post_safe(cs, ws_x_sub, rows);
        }
        if (probe_dump != nullptr && probe_dump->active) {
          std::snprintf(pbuf, sizeof(pbuf), "L%02d_after_moe_mean", l);
          capture_h_mean(pbuf);
        }
        if (!disable_early_cb_commit && !do_bucket_profile &&
            (probe_dump == nullptr || !probe_dump->active) &&
            rows <= 8U && l == 1 && (l + 1 < cfg.num_hidden_layers) &&
            !encoder_only_ced) {
          cs.end_compute();
          [cs.cb commit];
          cs.cb = [queue commandBuffer];
          if (cs.cb == nil) {
            throw std::runtime_error(
                "Failed to create continuation MTLCommandBuffer");
          }
        }
      }

      // 3. Final collapse + RMSNorm -> ws_x_norm[0..lrows) -> Head -> ws_logits_f32
      if (!encoder_only_ced) {
      cs.switch_bucket("lm_head");
      if (full_logits) {
        if (!final_norm_done) {
          encode_hc_collapse_norm(cs, final_norm_w, rows);
        }
        if (probe_dump != nullptr && probe_dump->active) {
          capture_buf(ws_x_norm, "final_norm", "f32", dim, sizeof(float));
        }
        encode_linear(cs, ws_x_norm, head_w, ws_logits_f32, rows);
      } else {
        std::vector<std::uint32_t> idxs(lrows);
        if (!logit_row_indices.empty()) {
          std::copy(logit_row_indices.begin(), logit_row_indices.end(),
                    idxs.begin());
        } else {
          for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
            idxs[bi] = static_cast<std::uint32_t>(bi) * seq_len + (seq_len - 1U);
          }
        }
        std::memcpy([ws_row_indices contents], idxs.data(),
                    lrows * sizeof(std::uint32_t));
        Dsv41CollapseRmsParamsHost cp{lrows, rows, dim, hc, 1U,
                                      static_cast<float>(cfg.rms_norm_eps)};
        {
          id<MTLComputeCommandEncoder> enc = cs.next_compute();
          [enc setComputePipelineState:pso_collapse_rms];
          [enc setBuffer:cur_h_stream() offset:0 atIndex:0];
          [enc setBuffer:ws_pre_mix offset:0 atIndex:1];
          set_plane(enc, final_norm_w.p0, 2);
          [enc setBuffer:ws_row_indices offset:0 atIndex:3];
          [enc setBuffer:ws_x_norm offset:0 atIndex:4];
          [enc setBytes:&cp length:sizeof(cp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(lrows, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_linear(cs, ws_x_norm, head_w, ws_logits_f32, lrows);
        if (gpu_argmax_only) {
          Dsv41ArgmaxParamsHost ap{lrows, static_cast<std::uint32_t>(cfg.vocab_size)};
          id<MTLComputeCommandEncoder> enc = cs.next_compute();
          [enc setComputePipelineState:pso_argmax];
          [enc setBuffer:ws_logits_f32 offset:0 atIndex:0];
          [enc setBuffer:ws_argmax_out offset:0 atIndex:1];
          [enc setBytes:&ap length:sizeof(ap) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(lrows, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          encode_f32_to_bf16(cs, ws_logits_f32, ws_logits_bf16,
                             std::min<std::uint32_t>(lrows, 128U) *
                                 static_cast<std::uint32_t>(cfg.vocab_size));
        }
      }

      // Seed MTP window KV caches for all rows on GPU if MTP is loaded
      if (mtp_enabled_cfg && !mtp_layers.empty() && capture_main_hidden) {
        cs.switch_bucket("other");
        encode_linear(cs, ws_main_hidden, mtp_main_proj, ws_x_in, rows);
        encode_rmsnorm(cs, ws_x_in, mtp_main_norm, ws_mtp_main_x, rows, dim,
                       static_cast<float>(cfg.rms_norm_eps));
        const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
        const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
        for (std::size_t m = 0; m < mtp_layers.size(); ++m) {
          const auto &mb = mtp_layers[m];
          encode_linear(cs, ws_mtp_main_x, mb.wkv, ws_kva, rows);
          encode_rmsnorm(cs, ws_kva, mb.kv_norm, ws_kv_chunk, rows, hd,
                         static_cast<float>(cfg.rms_norm_eps));
          if (batch_slots.size() == 1U) {
            encode_rope(cs, ws_kv_chunk, false, 1U, seq_len, 1U, hd,
                        static_cast<std::uint32_t>(slot_start_pos[0]), false);
          } else {
            encode_rope(cs, ws_kv_chunk, false, rows, 1U, 1U,
                        hd, 0U, false, ws_pos_buf, batch_pos_offset_bytes);
          }
          const std::uint32_t n_write = std::min(seq_len, win);
          const std::uint32_t t_begin = seq_len - n_write;
          for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
            SlotState *sl = batch_slots[bi];
            const std::uint32_t row_off =
                static_cast<std::uint32_t>(bi) * seq_len + t_begin;
            Dsv41WindowKvWriteParamsHost wp{
                1U, n_write, hd, win,
                static_cast<std::uint32_t>(slot_start_pos[bi]) + t_begin, hd};
            const std::uint32_t tot = n_write * hd;
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_win_kv_write];
            [enc setBuffer:ws_kv_chunk
                   offset:static_cast<NSUInteger>(row_off) * hd * sizeof(float)
                  atIndex:0];
            [enc setBuffer:sl->mtp_win_kv_cache[m] offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
        for (std::size_t bi = 0; bi < batch_slots.size(); ++bi) {
          batch_slots[bi]->mtp_kv_seeded_pos =
              slot_start_pos[bi] + static_cast<std::int32_t>(seq_len) - 1;
        }
      }
      } // if (!encoder_only_ced)

      cs.end_compute();
      id<MTLCommandBuffer> final_cb = cs.cb;
      if (do_bucket_profile && final_cb != nil) {
        cs.recorded_cbs.emplace_back(cs.cur_bucket, final_cb);
      }
      [final_cb commit];
      // Overlap next prefill chunk's Engram SSD staging behind current chunk's GPU execution.
      if (!disable_engram_overlap && has_engram && engram_bridge != nullptr &&
          batch_slots.size() == 1U && !prefetch_next_tokens.empty() &&
          prefetch_next_start_pos >= 0 &&
          (probe_dump == nullptr || !probe_dump->active) &&
          active_requests.load(std::memory_order_relaxed) <= 1ULL) {
        const std::size_t plen = prefetch_next_tokens.size();
        const std::size_t nh = static_cast<std::size_t>(hash_table.n_hash_cols);
        if (static_cast<std::uint64_t>(plen) * nh <= engram_max_rows_per_step &&
            static_cast<std::size_t>(prefetch_next_start_pos) + plen <=
                batch_slots[0]->engram_token_cache.size()) {
          drain_and_clear_engram_prefetch();
          std::array<std::int32_t, 1> ppos = {prefetch_next_start_pos};
          auto next_row_ids = prepare_engram_hashes(
              batch_slots, prefetch_next_tokens, ppos,
              static_cast<std::uint32_t>(plen));
          const std::uint64_t next_step = step_counter++;
          engram_bridge->begin_step_async(next_step, std::move(next_row_ids));
          prefetched_engram.valid = true;
          prefetched_engram.slot = batch_slots[0];
          prefetched_engram.start_pos = prefetch_next_start_pos;
          prefetched_engram.seq_len = static_cast<std::uint32_t>(plen);
          prefetched_engram.step_id = next_step;
          prefetched_engram.tokens.assign(prefetch_next_tokens.begin(),
                                          prefetch_next_tokens.end());
        }
      }
      [final_cb waitUntilCompleted];
      if (first_cb != nil && first_cb != final_cb) {
        [first_cb waitUntilCompleted];
      }
      if (probe_dump != nullptr && probe_dump->active) {
        probe_dump->flush_chunk_gpu(rows);
      }
      id<MTLCommandBuffer> err_cb =
          ([first_cb error] != nil)
              ? first_cb
              : (([final_cb error] != nil) ? final_cb : nil);
      if (err_cb != nil) {
        const char *msg = [[[err_cb error] localizedDescription] UTF8String];
        fault_error = msg ? msg : "Metal execution error";
        throw std::runtime_error("Metal GPU fault: " + fault_error);
      }
      if (profile_enabled) {
        if (do_bucket_profile) {
          double prev_gpu_end = 0.0;
          for (const auto &entry : cs.recorded_cbs) {
            id<MTLCommandBuffer> cbuf = entry.second;
            if (cbuf == nil) continue;
            const double s = [cbuf GPUStartTime];
            const double e = [cbuf GPUEndTime];
            if (e > s && s > 0.0) {
              const double adj_s = std::max(s, prev_gpu_end);
              if (e > adj_s) {
                step_buckets_ms[static_cast<std::size_t>(entry.first)] +=
                    (e - adj_s) * 1000.0;
              }
              prev_gpu_end = std::max(prev_gpu_end, e);
            }
          }
          for (double bms : step_buckets_ms) single_cb_gpu_ms += bms;
        } else if (first_cb != nil && first_cb != final_cb) {
          const double gs = [first_cb GPUStartTime];
          const double ge = [final_cb GPUEndTime];
          single_cb_gpu_ms =
              (ge > gs && gs > 0.0) ? (ge - gs) * 1000.0 : cb_gpu_ms(final_cb);
        } else {
          single_cb_gpu_ms = cb_gpu_ms(final_cb);
        }
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (profile_enabled) {
      const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double eng_io_ms =
          (has_engram && engram_bridge != nullptr) ? engram_bridge->step_io_ms(eng_step) : 0.0;
      const double eng_l1_ms =
          (has_engram && engram_bridge != nullptr) ? engram_bridge->step_l1_io_ms(eng_step) : 0.0;
      const double eng_l14_ms =
          (has_engram && engram_bridge != nullptr) ? engram_bridge->step_l14_io_ms(eng_step) : 0.0;
      const std::uint64_t eng_rows =
          (has_engram && engram_bridge != nullptr) ? engram_bridge->step_rows_read(eng_step) : 0ULL;
      prof.last_use_concurrent = step_use_concurrent;
      prof.last_slot_batch_mode = slot_batch_mode;
      if (batch_slots.size() == 1U) {
        if (seq_len == 1U) {
          record_bucket_stats(prof.ar, capture_buckets_ar, step_buckets_ms,
                              wall_ms, single_cb_gpu_ms, eng_io_ms, eng_l1_ms,
                              eng_l14_ms, eng_rows);
        } else if (seq_len <= 16U) {
          record_bucket_stats(prof.ver, capture_buckets_ver, step_buckets_ms,
                              wall_ms, single_cb_gpu_ms, eng_io_ms, eng_l1_ms,
                              eng_l14_ms, eng_rows);
        } else {
          record_bucket_stats(prof.prefill, capture_buckets_prefill,
                              step_buckets_ms, wall_ms, single_cb_gpu_ms,
                              eng_io_ms, eng_l1_ms, eng_l14_ms, eng_rows);
        }
      } else {
        prof.batched_batch_size = static_cast<std::uint32_t>(batch_slots.size());
        record_bucket_stats(prof.batched, capture_buckets_batched,
                            step_buckets_ms, wall_ms, single_cb_gpu_ms,
                            eng_io_ms, eng_l1_ms, eng_l14_ms, eng_rows);
      }
    }

    if (encoder_only_ced) {
      batch_slots[0]->decoder_win_valid_from =
          static_cast<std::uint32_t>(slot_start_pos[0]) + seq_len;
      ForwardOutputs out;
      out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      return out;
    }

    ForwardOutputs out;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!encoder_only_ced && batch_slots.size() == 1U && seq_len >= 2U &&
        seq_len <= 16U && !row_exact_mode && !mivt_flags.disable_verify &&
        ws_moe_ind_meta != nil && cfg.num_hidden_layers > 0 &&
        routed_expert_bytes_per_layer.size() ==
            static_cast<std::size_t>(cfg.num_hidden_layers)) {
      const std::uint32_t p_h = align_up(dim, 64U);
      const std::uint32_t p_i =
          align_up(static_cast<std::uint32_t>(cfg.moe_intermediate_size), 64U);
      const bool use_v4_ver = (seq_len <= 8U) && !disable_fast_verify &&
                              !disable_verify_via_decode &&
                              ((p_i & 63U) == 0U) && ((p_h & 63U) == 0U);
      const bool use_split_bkt = use_v4_ver && !disable_bucketize_split;
      const std::size_t u_word = use_split_bkt ? 12U : 3U;
      const auto *meta_u32 =
          static_cast<const std::uint32_t *>([ws_moe_ind_meta contents]);
      std::uint64_t sum_u = 0ULL;
      std::uint64_t routed_bytes = 0ULL;
      const std::size_t L = static_cast<std::size_t>(cfg.num_hidden_layers);
      for (std::size_t l = 0; l < L; ++l) {
        const std::uint32_t u_l = meta_u32[l * 16U + u_word];
        sum_u += u_l;
        routed_bytes += static_cast<std::uint64_t>(u_l) *
                        routed_expert_bytes_per_layer[l];
      }
      out.verify_unique_experts_avg =
          static_cast<double>(sum_u) / static_cast<double>(L);
      out.verify_routed_bytes = routed_bytes;
      out.verify_read_bytes = dense_backbone_bytes_per_step + routed_bytes;
    }
    if (!full_logits && gpu_argmax_only) {
      out.argmax_tokens.resize(lrows);
      std::memcpy(out.argmax_tokens.data(), [ws_argmax_out contents],
                  static_cast<std::size_t>(lrows) * sizeof(std::int32_t));
    } else if (full_logits || !skip_cpu_logits_copy) {
      const std::size_t logit_cnt =
          static_cast<std::size_t>(lrows) * static_cast<std::size_t>(cfg.vocab_size);
      out.logits.resize(logit_cnt);
      std::memcpy(out.logits.data(), [ws_logits_f32 contents],
                  logit_cnt * sizeof(float));
    }
    if (capture_main_hidden) {
      const std::size_t mh_cnt = static_cast<std::size_t>(rows) * n_tgt * dim;
      out.main_hidden.resize(mh_cnt);
      std::memcpy(out.main_hidden.data(), [ws_main_hidden contents],
                  mh_cnt * sizeof(float));
    }
    return out;
  }

  std::vector<std::int32_t> sample_batch_from_gpu_bf16_logits(
      std::span<const PositionSamplingRow> prows) {
    const auto res = pos_sampler->sample(prows);
    std::vector<std::int32_t> out(prows.size());
    for (std::size_t r = 0; r < prows.size(); ++r) {
      out[r] = static_cast<std::int32_t>(res.tokens[r]);
    }
    return out;
  }

  std::vector<std::int32_t> sample_from_gpu_bf16_logits(
      std::uint32_t lrows, const SamplingSpec &sp,
      std::span<const std::uint64_t> positions) {
    std::vector<PositionSamplingRow> prows(lrows);
    for (std::uint32_t r = 0; r < lrows; ++r) {
      PositionSamplingRow row{};
      row.seed = sp.seed;
      row.position = positions[r];
      row.purpose = target_sampling_purpose;
      row.temperature = sp.temperature;
      row.top_p = sp.top_p;
      row.min_p = sp.min_p;
      row.top_k = static_cast<std::uint32_t>(std::max(0, sp.top_k));
      row.valid = 1U;
      prows[r] = row;
    }
    return sample_batch_from_gpu_bf16_logits(prows);
  }

  [[nodiscard]] omlx::m5::detail::AdaptiveSpecController
  make_dsv41_spec_controller() const {
    omlx::m5::detail::SpecControllerConfig sc{};
    sc.mode = omlx::m5::detail::SpecSearchMode::Auto;
    sc.max_draft_tokens = static_cast<std::uint32_t>(std::max(1, cfg.dspark_block_size));
    sc.max_slots = 1U;
    sc.hidden_size = static_cast<std::uint32_t>(cfg.hidden_size);
    sc.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    sc.num_experts = static_cast<std::uint32_t>(cfg.n_routed_experts);
    sc.experts_per_token = static_cast<std::uint32_t>(cfg.num_experts_per_tok);
    sc.warmup_rounds = 2U;
    sc.gpu_cores = 80U;
    sc.is_deepseek_v41_dspark = true;
    sc.dsv41_confidence_threshold = static_cast<double>(dsv41_conf_threshold);
    sc.dsv41_use_confidence_cut = !disable_confidence_cut;
    return omlx::m5::detail::AdaptiveSpecController(sc);
  }

  // Run DSpark 3L MTP draft on GPU (`k_out` draft tokens, <= blk) for single slot.
  // T=0 runs MTP transformer + all Markov Head steps inside ONE single MTLCommandBuffer.
  // When `out_conf != nullptr`, also populates per-step top-1 softmax probabilities
  // for deterministic ConfidenceCut clipping.
  std::vector<std::int32_t> run_dspark_draft(SlotState &sl,
                                             std::int32_t seed_token_id,
                                             std::span<const float> main_hidden,
                                             std::int32_t start_pos,
                                             const SamplingSpec &sp_draft,
                                             std::uint32_t target_k = 0U,
                                             std::vector<float> *out_conf = nullptr) {
    const std::uint32_t blk = static_cast<std::uint32_t>(cfg.dspark_block_size);
    const std::uint32_t k_out =
        (target_k > 0U && target_k <= blk) ? target_k : blk;
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t n_heads = static_cast<std::uint32_t>(cfg.num_attention_heads);
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t rd = static_cast<std::uint32_t>(cfg.qk_rope_head_dim);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const std::uint32_t n_tgt = static_cast<std::uint32_t>(
        std::max<std::size_t>(1, cfg.dspark_target_layer_ids.size()));
    const std::uint32_t m_rank = static_cast<std::uint32_t>(cfg.dspark_markov_rank);
    const std::uint32_t dspark_exp = static_cast<std::uint32_t>(
        cfg.dspark_n_routed_experts > 0 ? cfg.dspark_n_routed_experts
                                        : cfg.n_routed_experts);
    const std::uint32_t dspark_topk = static_cast<std::uint32_t>(
        cfg.dspark_num_experts_per_tok > 0 ? cfg.dspark_num_experts_per_tok
                                           : cfg.num_experts_per_tok);
    allocate_workspace(blk, std::max(64U, win + blk), blk);

    const bool kv_already_seeded =
        (sl.mtp_kv_seeded_pos == start_pos) && !row_exact_mode;
    const bool use_zero_copy_attn =
        (hd == 512U) && ((n_heads & 3U) == 0U) && !row_exact_mode &&
        !disable_fast_csa2;
    const bool use_fused_markov =
        mtp_markov_head.is_q8() && (m_rank >= 64U) && (m_rank <= 256U) &&
        ((m_rank & 63U) == 0U) && !row_exact_mode &&
        (static_cast<std::uint32_t>(cfg.vocab_size) <= 262144U);

    if (!kv_already_seeded) {
      std::memcpy([ws_main_hidden contents], main_hidden.data(),
                  n_tgt * dim * sizeof(float));
    }
    std::vector<std::int32_t> draft_in(blk, cfg.dspark_noise_token_id);
    draft_in[0] = seed_token_id;
    std::memcpy([ws_token_ids contents], draft_in.data(),
                blk * sizeof(std::int32_t));
    std::memcpy([ws_mtp_seed_tok contents], &seed_token_id, sizeof(std::int32_t));

    const std::uint32_t n_win_vis =
        std::min<std::uint32_t>(win, static_cast<std::uint32_t>(start_pos + 1));
    const std::uint32_t d_topk_len = n_win_vis + blk;
    if (!use_zero_copy_attn) {
      std::vector<std::int32_t> topk_idx(blk * d_topk_len);
      for (std::uint32_t k = 0; k < blk; ++k) {
        for (std::uint32_t wi = 0; wi < n_win_vis; ++wi) {
          topk_idx[k * d_topk_len + wi] = static_cast<std::int32_t>(wi);
        }
        for (std::uint32_t bi = 0; bi < blk; ++bi) {
          topk_idx[k * d_topk_len + n_win_vis + bi] =
              static_cast<std::int32_t>(win + bi);
        }
      }
      std::memcpy([ws_mtp_topk contents], topk_idx.data(),
                  topk_idx.size() * sizeof(std::int32_t));
    }

    const auto td0 = std::chrono::steady_clock::now();
    double draft_3l_head_gpu_ms = 0.0;
    double draft_markov_gpu_ms = 0.0;
    const bool greedy = (sp_draft.temperature <= 0.0F);
    const bool use_concurrent = !disable_fused_hc && !row_exact_mode;
    h_stream_idx = 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      ComputeStream cs{cb, nil, queue, false, use_concurrent, false, 8, {}};
      const bool mtp_fuse_hc =
          !disable_fused_hc && ((dim & 3U) == 0U) && (dim <= 5120U) && (hc <= 8U);
      if (!kv_already_seeded) {
        encode_linear(cs, ws_main_hidden, mtp_main_proj, ws_x_in, 1U);
        encode_rmsnorm(cs, ws_x_in, mtp_main_norm, ws_mtp_main_x, 1U, dim,
                       static_cast<float>(cfg.rms_norm_eps));
      }

      if (embed_w.is_q8()) {
        const std::uint32_t pk = static_cast<std::uint32_t>(
            embed_w.padded_k > 0 ? embed_w.padded_k : align_up(dim, 64U));
        Dsv41EmbedParamsHost ep{blk, dim, pk, hc, 1U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(!kv_already_seeded);
        [enc setComputePipelineState:pso_embed_q8];
        set_plane(enc, embed_w.p0, 0);
        set_plane(enc, embed_w.p1, 1);
        set_plane(enc, embed_w.p2, 2);
        [enc setBuffer:ws_token_ids offset:0 atIndex:3];
        [enc setBuffer:cur_h_stream() offset:0 atIndex:4];
        [enc setBuffer:ws_pre_mix offset:0 atIndex:5];
        [enc setBytes:&ep length:sizeof(ep) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, blk, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      } else {
        Dsv41EmbedDirectParamsHost ep{blk, dim, hc, embed_w.is_f32() ? 1U : 0U, 1U};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(!kv_already_seeded);
        [enc setComputePipelineState:pso_embed_direct];
        set_plane(enc, embed_w.p0, 0);
        [enc setBuffer:ws_token_ids offset:0 atIndex:1];
        [enc setBuffer:cur_h_stream() offset:0 atIndex:2];
        [enc setBuffer:ws_pre_mix offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, blk, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }

      bool mtp_skip_attn_collapse = false;
      bool mtp_final_norm_done = false;
      for (std::size_t m = 0; m < mtp_layers.size(); ++m) {
        const auto &lw = mtp_layers[m];
        if (!mtp_skip_attn_collapse) {
          encode_hc_collapse_norm(cs, lw.attn_norm, blk);
        }
        mtp_skip_attn_collapse = false;
        encode_hc_pre(cs, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                      lw.attn_norm, blk);

        if (!kv_already_seeded) {
          encode_linear(cs, ws_mtp_main_x, lw.wkv, ws_kva, 1U);
          encode_rmsnorm(cs, ws_kva, lw.kv_norm, ws_kv_chunk, 1U, hd,
                         static_cast<float>(cfg.rms_norm_eps));
          encode_rope(cs, ws_kv_chunk, false, 1U, 1U, 1U, hd,
                      static_cast<std::uint32_t>(start_pos), false);
          {
            Dsv41WindowKvWriteParamsHost wp{
                1U, 1U, hd, win, static_cast<std::uint32_t>(start_pos), hd};
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_win_kv_write];
            [enc setBuffer:ws_kv_chunk offset:0 atIndex:0];
            [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((hd + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }

        const std::uint32_t draft_sp = static_cast<std::uint32_t>(start_pos + 1);
        const bool use_ov_q8_nax =
            use_concurrent && !disable_smallm_nax && !disable_fast_linear &&
            blk >= 2U && blk <= 8U && lw.wq_a.is_q8() && lw.wkv.is_q8() &&
            (lw.wq_a.cols >= 64) && ((lw.wq_a.cols & 63) == 0) &&
            (lw.wkv.cols >= 64) && ((lw.wkv.cols & 63) == 0);
        std::uint32_t wqa_sk = 1U;
        std::uint32_t wkv_sk = 1U;
        if (use_ov_q8_nax) {
          wqa_sk = encode_q8_smallm_nax_part(cs, ws_x_norm, lw.wq_a, ws_qa, 0U,
                                             blk, 1U, true, true);
          wkv_sk = encode_q8_smallm_nax_part(cs, ws_x_norm, lw.wkv, ws_kva,
                                             kSplitKSliceBudgetBytes, blk, 1U,
                                             true, false);
          if (wqa_sk > 1U || wkv_sk > 1U) {
            bool bar = true;
            if (wqa_sk > 1U) {
              encode_splitk_reduce(
                  cs, ws_splitk_part, 0U, ws_qa,
                  blk * static_cast<std::uint32_t>(lw.wq_a.rows), wqa_sk, bar);
              bar = false;
            }
            if (wkv_sk > 1U) {
              encode_splitk_reduce(
                  cs, ws_splitk_part, kSplitKSliceBudgetBytes, ws_kva,
                  blk * static_cast<std::uint32_t>(lw.wkv.rows), wkv_sk, bar);
            }
          }
        } else {
          encode_linear(cs, ws_x_norm, lw.wq_a, ws_qa, blk);
          encode_linear(cs, ws_x_norm, lw.wkv, ws_kva, blk, 1U, 1.0F,
                        lw.wkv.is_mivfp4());
        }

        encode_rmsnorm(cs, ws_qa, lw.q_norm, ws_qr, blk,
                       static_cast<std::uint32_t>(cfg.q_lora_rank),
                       static_cast<float>(cfg.rms_norm_eps), true);
        encode_rmsnorm(cs, ws_kva, lw.kv_norm, ws_kv_chunk, blk, hd,
                       static_cast<float>(cfg.rms_norm_eps), false);

        if (use_concurrent && lw.wq_b.is_mivfp4()) {
          encode_linear_fwht64_only(cs, ws_qr, lw.wq_b, ws_rot_buf, blk, true);
          encode_rope(cs, ws_kv_chunk, false, 1U, blk, 1U, hd, draft_sp, false,
                      nil, 0, false);
          encode_linear_mivfp4_post_fwht(cs, ws_rot_buf, lw.wq_b, ws_q, blk,
                                         true);
        } else {
          encode_linear(cs, ws_qr, lw.wq_b, ws_q, blk);
          encode_rope(cs, ws_kv_chunk, false, 1U, blk, 1U, hd, draft_sp, false,
                      nil, 0, false);
        }
        encode_rope(cs, ws_q, false, 1U, blk, n_heads, hd, draft_sp, false, nil,
                    0, true);

        if (use_zero_copy_attn) {
          const std::uint32_t total_keys = n_win_vis + blk;
          std::uint32_t num_splits = (total_keys <= 64U) ? 4U : 8U;
          num_splits = std::max(1U, std::min(num_splits, total_keys));
          num_splits = std::min(num_splits, 16U);
          Dsv41Csa2SplitKvParamsHost sp_skv{
              .bsz = 1U,
              .seq_len = blk,
              .heads = n_heads,
              .head_dim = hd,
              .rope_dim = rd,
              .win_size = win,
              .start_pos = draft_sp,
              .comp_k = n_win_vis,
              .max_compress_len = 0U,
              .is_fp4 = 0U,
              .record_bytes = 0U,
              .disable_sink = 0U,
              .inverse_rope = 1U,
              .num_splits = num_splits,
              .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
          };
          {
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_mtp_mqa_splitkv];
            [enc setBuffer:ws_q offset:0 atIndex:0];
            [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:1];
            [enc setBuffer:ws_kv_chunk offset:0 atIndex:2];
            [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:3];
            [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:4];
            [enc setBytes:&sp_skv length:sizeof(sp_skv) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blk * (n_heads >> 2U),
                                                  num_splits, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          {
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_csa2_mqa_reduce];
            [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:0];
            [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:1];
            set_plane(enc, lw.attn_sink.p0, 2);
            [enc setBuffer:inv_freq_std_buf offset:0 atIndex:3];
            [enc setBuffer:ws_attn_out offset:0 atIndex:4];
            [enc setBytes:&sp_skv length:sizeof(sp_skv) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blk * n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        } else {
          encode_copy_f32(cs, sl.mtp_win_kv_cache[m], 0, ws_mtp_kv_cat, 0,
                          win * hd);
          encode_copy_f32(cs, ws_kv_chunk, 0, ws_mtp_kv_cat,
                          static_cast<NSUInteger>(win) * hd * sizeof(float),
                          blk * hd);

          struct SparseParamsHost {
            std::uint32_t bsz, seq_len, heads, d, kv_len, topk;
            float softmax_scale;
            std::uint32_t disable_attn_sink;
          } sp_a{1U, blk, n_heads, hd, win + blk, d_topk_len,
                 1.0F / std::sqrt(static_cast<float>(hd)), 0U};
          {
            id<MTLComputePipelineState> pso_sp = ensure_sparse_attn_pso();
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_sp];
            [enc setBuffer:ws_q offset:0 atIndex:0];
            [enc setBuffer:ws_mtp_kv_cat offset:0 atIndex:1];
            set_plane(enc, lw.attn_sink.p0, 2);
            [enc setBuffer:ws_mtp_topk offset:0 atIndex:3];
            [enc setBuffer:ws_attn_out offset:0 atIndex:4];
            [enc setBytes:&sp_a length:sizeof(sp_a) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blk * n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          encode_rope(cs, ws_attn_out, false, 1U, blk, n_heads,
                      rd > 0 ? hd : hd, draft_sp, true);
        }
        encode_linear(cs, ws_attn_out, lw.wo_a, ws_wo_a_out, blk,
                      static_cast<std::uint32_t>(cfg.o_groups));
        encode_linear(cs, ws_wo_a_out, lw.wo_b, ws_x_sub, blk);
        if (mtp_fuse_hc) {
          encode_hc_post_collapse_rmsnorm(cs, ws_x_sub, nil, lw.ffn_norm, blk);
        } else {
          encode_hc_post_safe(cs, ws_x_sub, blk);
          encode_hc_collapse_norm(cs, lw.ffn_norm, blk);
        }
        encode_hc_pre(cs, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                      lw.ffn_norm, blk);
        encode_block_moe(cs, lw, blk, dspark_exp, dspark_topk, nullptr, false, 0U);
        if (mtp_fuse_hc) {
          if (m + 1 < mtp_layers.size()) {
            encode_hc_post_collapse_rmsnorm(cs, ws_x_sub, nil,
                                            mtp_layers[m + 1].attn_norm, blk);
            mtp_skip_attn_collapse = true;
          } else {
            encode_hc_post_collapse_rmsnorm(cs, ws_x_sub, nil, mtp_final_norm,
                                            blk);
            mtp_final_norm_done = true;
          }
        } else {
          encode_hc_post_safe(cs, ws_x_sub, blk);
        }
      }

      if (!mtp_final_norm_done) {
        encode_hc_collapse_norm(cs, mtp_final_norm, blk);
      }
      encode_linear(cs, ws_x_norm, head_w, ws_logits_f32, k_out);

      if (greedy) {
        const std::uint32_t pk_m = static_cast<std::uint32_t>(
            mtp_markov_head.padded_k > 0 ? mtp_markov_head.padded_k
                                         : align_up(m_rank, 64U));
        const std::uint32_t vocab_u = static_cast<std::uint32_t>(cfg.vocab_size);
        constexpr std::uint32_t kRowsPerTg = 64U;
        const std::uint32_t num_tgs = (vocab_u + kRowsPerTg - 1U) / kRowsPerTg;
        for (std::uint32_t i = 0; i < k_out; ++i) {
          {
            Dsv41MarkovGatherParamsHost mgp{m_rank, pk_m, i};
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_markov_gather];
            set_plane(enc, mtp_markov_embed.p0, 0);
            set_plane(enc, mtp_markov_embed.p1, 1);
            set_plane(enc, mtp_markov_embed.p2, 2);
            [enc setBuffer:ws_mtp_seed_tok offset:0 atIndex:3];
            [enc setBuffer:ws_mtp_draft_toks offset:0 atIndex:4];
            [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:5];
            [enc setBytes:&mgp length:sizeof(mgp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((m_rank + 63U) / 64U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          }
          if (use_fused_markov) {
            Dsv41MarkovHeadPartParamsHost mp{
                vocab_u, m_rank, pk_m, pk_m >> 6U, i, kRowsPerTg, 0U, 1U};
            {
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_markov_head_add_argmax_part];
              [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:0];
              set_plane(enc, mtp_markov_head.p0, 1);
              set_plane(enc, mtp_markov_head.p1, 2);
              set_plane(enc, mtp_markov_head.p2, 3);
              [enc setBuffer:ws_logits_f32 offset:0 atIndex:4];
              [enc setBuffer:ws_logits_bf16 offset:0 atIndex:5];
              [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:6];
              [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:7];
              [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:8];
              [enc setBytes:&mp length:sizeof(mp) atIndex:9];
              [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
              Dsv41MarkovArgmaxReduceParamsHost rp{num_tgs, i, 1U};
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_markov_argmax_reduce];
              [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:0];
              [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:1];
              [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:2];
              [enc setBuffer:ws_mtp_draft_toks offset:0 atIndex:3];
              [enc setBuffer:ws_mtp_conf_out offset:0 atIndex:4];
              [enc setBytes:&rp length:sizeof(rp) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          } else {
            encode_linear(cs, ws_mtp_markov_cur, mtp_markov_head,
                          ws_mtp_markov_logits, 1U);
            {
              Dsv41MarkovAddArgmaxParamsHost map{vocab_u, i, 0U, 1U, 1U};
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_markov_add_argmax];
              [enc setBuffer:ws_logits_f32 offset:0 atIndex:0];
              [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:1];
              [enc setBuffer:ws_logits_bf16 offset:0 atIndex:2];
              [enc setBuffer:ws_mtp_draft_toks offset:0 atIndex:3];
              [enc setBuffer:ws_mtp_conf_out offset:0 atIndex:4];
              [enc setBytes:&map length:sizeof(map) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          }
        }
      }

      cs.end_compute();
      [cs.cb commit];
      [cs.cb waitUntilCompleted];
      if (profile_enabled) {
        draft_3l_head_gpu_ms = cb_gpu_ms(cs.cb);
      }
    }
    const auto td1 = std::chrono::steady_clock::now();
    if (profile_enabled) {
      ++prof.mtp_draft_calls;
      prof.mtp_draft_wall_ms +=
          std::chrono::duration<double, std::milli>(td1 - td0).count();
      prof.mtp_draft_3l_head_gpu_ms += draft_3l_head_gpu_ms;
      prof.mtp_draft_markov_gpu_ms += draft_markov_gpu_ms;
    }

    std::vector<std::int32_t> out_ids(k_out);
    if (out_conf != nullptr) {
      out_conf->assign(k_out, 0.0F);
    }
    if (greedy) {
      std::memcpy(out_ids.data(), [ws_mtp_draft_toks contents],
                  k_out * sizeof(std::int32_t));
      if (out_conf != nullptr) {
        std::memcpy(out_conf->data(), [ws_mtp_conf_out contents],
                    k_out * sizeof(float));
      }
      return out_ids;
    }

    const std::uint32_t pk_m = static_cast<std::uint32_t>(
        mtp_markov_head.padded_k > 0 ? mtp_markov_head.padded_k
                                     : align_up(m_rank, 64U));
    const std::uint32_t vocab_u = static_cast<std::uint32_t>(cfg.vocab_size);
    constexpr std::uint32_t kRowsPerTg = 64U;
    const std::uint32_t num_tgs = (vocab_u + kRowsPerTg - 1U) / kRowsPerTg;
    for (std::uint32_t i = 0; i < k_out; ++i) {
      const bool need_conf = (out_conf != nullptr);
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        ComputeStream cs{cb, nil, queue, false, use_concurrent, false, 8, {}};
        {
          Dsv41MarkovGatherParamsHost mgp{m_rank, pk_m, i};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
          [enc setComputePipelineState:pso_markov_gather];
          set_plane(enc, mtp_markov_embed.p0, 0);
          set_plane(enc, mtp_markov_embed.p1, 1);
          set_plane(enc, mtp_markov_embed.p2, 2);
          [enc setBuffer:ws_mtp_seed_tok offset:0 atIndex:3];
          [enc setBuffer:ws_mtp_draft_toks offset:0 atIndex:4];
          [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:5];
          [enc setBytes:&mgp length:sizeof(mgp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((m_rank + 63U) / 64U, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        if (use_fused_markov) {
          Dsv41MarkovHeadPartParamsHost mp{
              vocab_u, m_rank, pk_m, pk_m >> 6U, i, kRowsPerTg, 1U, need_conf ? 1U : 0U};
          {
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_markov_head_add_argmax_part];
            [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:0];
            set_plane(enc, mtp_markov_head.p0, 1);
            set_plane(enc, mtp_markov_head.p1, 2);
            set_plane(enc, mtp_markov_head.p2, 3);
            [enc setBuffer:ws_logits_f32 offset:0 atIndex:4];
            [enc setBuffer:ws_logits_bf16 offset:0 atIndex:5];
            [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:6];
            [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:7];
            [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          if (need_conf) {
            Dsv41MarkovArgmaxReduceParamsHost rp{num_tgs, i, 0U};
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_markov_argmax_reduce];
            [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:0];
            [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:1];
            [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:2];
            [enc setBuffer:ws_mtp_draft_toks offset:0 atIndex:3];
            [enc setBuffer:ws_mtp_conf_out offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        } else {
          encode_linear(cs, ws_mtp_markov_cur, mtp_markov_head,
                        ws_mtp_markov_logits, 1U);
          {
            Dsv41MarkovAddArgmaxParamsHost map{vocab_u, i, 1U, need_conf ? 1U : 0U, 0U};
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_markov_add_argmax];
            [enc setBuffer:ws_logits_f32 offset:0 atIndex:0];
            [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:1];
            [enc setBuffer:ws_logits_bf16 offset:0 atIndex:2];
            [enc setBuffer:ws_mtp_draft_toks offset:0 atIndex:3];
            [enc setBuffer:ws_mtp_conf_out offset:0 atIndex:4];
            [enc setBytes:&map length:sizeof(map) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
        cs.end_compute();
        [cb commit];
        [cb waitUntilCompleted];
      }
      if (need_conf) {
        (*out_conf)[i] = static_cast<const float *>([ws_mtp_conf_out contents])[i];
      }
      const std::uint64_t pos_i = static_cast<std::uint64_t>(start_pos) + 2ULL + i;
      const auto sampled = sample_from_gpu_bf16_logits(
          1U, sp_draft, std::span<const std::uint64_t>(&pos_i, 1U));
      out_ids[i] = sampled[0];
      static_cast<std::int32_t *>([ws_mtp_draft_toks contents])[i] = sampled[0];
    }
    return out_ids;
  }

  id<MTLComputePipelineState> pso_sparse_attn_cached = nil;
  id<MTLComputePipelineState> ensure_sparse_attn_pso() {
    if (pso_sparse_attn_cached == nil) {
      id<MTLLibrary> lib = load_lib("omlx_m5_deepseek_v41_mla_csa2.metallib");
      pso_sparse_attn_cached = make_pso(lib, "dsv41_sparse_attn_f32");
    }
    return pso_sparse_attn_cached;
  }

  std::int32_t sample_row(std::span<const float> logits_row,
                          const SamplingSpec &sp, std::uint64_t pos,
                          const std::vector<std::int32_t> &history) {
    if (sp.temperature <= 0.0F && !sp.has_penalties()) {
      std::int32_t best = 0;
      float bv = -std::numeric_limits<float>::infinity();
      for (std::int32_t v = 0; v < cfg.vocab_size; ++v) {
        if (logits_row[static_cast<std::size_t>(v)] > bv) {
          bv = logits_row[static_cast<std::size_t>(v)];
          best = v;
        }
      }
      return best;
    }

    std::vector<float> tmp(logits_row.begin(), logits_row.end());
    if (sp.has_penalties() && !history.empty()) {
      const std::size_t ctx_n = static_cast<std::size_t>(
          std::min<std::size_t>(history.size(), sp.repetition_context_size));
      std::vector<std::uint16_t> counts(static_cast<std::size_t>(cfg.vocab_size), 0U);
      for (std::size_t i = history.size() - ctx_n; i < history.size(); ++i) {
        const std::int32_t t = history[i];
        if (t >= 0 && t < cfg.vocab_size) {
          ++counts[static_cast<std::size_t>(t)];
        }
      }
      for (std::int32_t v = 0; v < cfg.vocab_size; ++v) {
        const auto c = counts[static_cast<std::size_t>(v)];
        if (c == 0U) continue;
        float &s = tmp[static_cast<std::size_t>(v)];
        if (sp.repetition_penalty != 1.0F) {
          s = (s < 0.0F) ? (s * sp.repetition_penalty)
                         : (s / sp.repetition_penalty);
        }
        s -= sp.presence_penalty;
        s -= static_cast<float>(c) * sp.frequency_penalty;
      }
    }

    std::memcpy([ws_logits_f32 contents], tmp.data(), tmp.size() * sizeof(float));
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      ComputeStream cs{cb, nil};
      encode_f32_to_bf16(cs, ws_logits_f32, ws_logits_bf16,
                         static_cast<std::uint32_t>(cfg.vocab_size));
      cs.end_compute();
      [cb commit];
      [cb waitUntilCompleted];
    }
    return sample_from_gpu_bf16_logits(1U, sp, std::span<const std::uint64_t>(&pos, 1U))[0];
  }

  // GPU-only verify backup & rollback (replaces 44 MB CPU save_comp_state)
  void gpu_save_verify_state(const SlotState &sl, std::uint32_t sp,
                             std::uint32_t vlen) const {
    if (vlen == 0U || vlen > 16U) return;
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const auto ts0 = std::chrono::steady_clock::now();
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      ComputeStream cs{cb, nil, queue, false, true, false, 8, {}};
      for (std::size_t l = 0; l < sl.win_kv_cache.size(); ++l) {
        Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, 0U, vlen, 0U, hd};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_verify_win_ring_copy];
        [enc setBuffer:sl.win_kv_cache[l] offset:0 atIndex:0];
        [enc setBuffer:ws_verify_win_bak[l] offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(vlen, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const std::int32_t ratio =
            (l < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 0;
        if (ratio > 1 && l < ws_verify_comp_bak_kv.size() &&
            ws_verify_comp_bak_kv[l] != nil && sl.comp_kv_state[l] != nil) {
          const std::uint32_t cnt = static_cast<std::uint32_t>(ratio) * hd;
          encode_copy_f32(cs, sl.comp_kv_state[l], 0, ws_verify_comp_bak_kv[l], 0, cnt, false);
          encode_copy_f32(cs, sl.comp_sc_state[l], 0, ws_verify_comp_bak_sc[l], 0, cnt, false);
        }
      }
      for (std::size_t m = 0; m < sl.mtp_win_kv_cache.size(); ++m) {
        Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, 0U, vlen, 0U, hd};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_verify_win_ring_copy];
        [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:0];
        [enc setBuffer:ws_verify_mtp_win_bak[m] offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(vlen, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      cs.end_compute();
      [cb commit];
      if (profile_enabled) {
        [cb waitUntilCompleted];
      }
    }
    if (profile_enabled) {
      const auto ts1 = std::chrono::steady_clock::now();
      ++prof.verify_save_calls;
      prof.verify_save_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    }
  }

  void gpu_restore_verify_state(SlotState &sl, std::uint32_t sp,
                                std::uint32_t accepted, std::uint32_t vlen) const {
    if (accepted + 1U >= vlen) return;
    const auto tr0 = std::chrono::steady_clock::now();
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const std::uint32_t idx_begin = accepted + 1U;
    const std::uint32_t n_restore = vlen - idx_begin;
    const std::uint32_t new_pos = sp + accepted + 1U;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      ComputeStream cs{cb, nil, queue, false, true, false, 8, {}};
      for (std::size_t l = 0; l < sl.win_kv_cache.size(); ++l) {
        Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, idx_begin, vlen, 1U, hd};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_verify_win_ring_copy];
        [enc setBuffer:sl.win_kv_cache[l] offset:0 atIndex:0];
        [enc setBuffer:ws_verify_win_bak[l] offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_restore, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const std::uint32_t ratio =
            (l < cfg.compress_ratios.size())
                ? static_cast<std::uint32_t>(cfg.compress_ratios[l])
                : 0U;
        if (ratio > 1U && sl.comp_kv_state[l] != nil && sl.comp_sc_state[l] != nil) {
          const std::uint32_t rem = new_pos % ratio;
          if (rem > 0U) {
            Dsv41VerifyCompReconstructParamsHost cp{hd, ratio, sp, new_pos};
            id<MTLComputeCommandEncoder> cenc = cs.next_compute(false);
            [cenc setComputePipelineState:pso_verify_comp_reconstruct];
            [cenc setBuffer:sl.comp_kv_state[l] offset:0 atIndex:0];
            [cenc setBuffer:sl.comp_sc_state[l] offset:0 atIndex:1];
            [cenc setBuffer:ws_verify_comp_bak_kv[l] offset:0 atIndex:2];
            [cenc setBuffer:ws_verify_comp_bak_sc[l] offset:0 atIndex:3];
            [cenc setBuffer:ws_comp_verify_kv[l] offset:0 atIndex:4];
            [cenc setBuffer:ws_comp_verify_sc[l] offset:0 atIndex:5];
            [cenc setBytes:&cp length:sizeof(cp) atIndex:6];
            [cenc dispatchThreadgroups:MTLSizeMake(rem, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
      }
      for (std::size_t m = 0; m < sl.mtp_win_kv_cache.size(); ++m) {
        Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, idx_begin, vlen, 1U, hd};
        id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
        [enc setComputePipelineState:pso_verify_win_ring_copy];
        [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:0];
        [enc setBuffer:ws_verify_mtp_win_bak[m] offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_restore, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      cs.end_compute();
      [cb commit];
      [cb waitUntilCompleted];
    }
    if (profile_enabled) {
      const auto tr1 = std::chrono::steady_clock::now();
      ++prof.verify_restore_calls;
      prof.verify_restore_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
    }
  }

  // Stage S6-D-4: Multi-slot GPU verify backup & rollback in ONE MTLCommandBuffer.
  void gpu_save_verify_state_batch(std::span<SlotState *const> bslots,
                                   std::span<const std::uint32_t> sps,
                                   std::uint32_t vlen) const {
    if (bslots.empty() || vlen == 0U || vlen > 16U) return;
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const std::uint64_t win_slot_stride = 16ULL * hd * sizeof(float);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      ComputeStream cs{cb, nil, queue, false, true, false, 8, {}};
      for (std::size_t bi = 0; bi < bslots.size(); ++bi) {
        const SlotState &sl = *bslots[bi];
        const std::uint32_t sp = sps[bi];
        const NSUInteger win_off = static_cast<NSUInteger>(bi * win_slot_stride);
        for (std::size_t l = 0; l < sl.win_kv_cache.size(); ++l) {
          Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, 0U, vlen, 0U, hd};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_verify_win_ring_copy];
          [enc setBuffer:sl.win_kv_cache[l] offset:0 atIndex:0];
          [enc setBuffer:ws_verify_win_bak[l] offset:win_off atIndex:1];
          [enc setBytes:&rp length:sizeof(rp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(vlen, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          const std::int32_t ratio =
              (l < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 0;
          if (ratio > 1 && l < ws_verify_comp_bak_kv.size() &&
              ws_verify_comp_bak_kv[l] != nil && sl.comp_kv_state[l] != nil) {
            const std::uint32_t cnt = static_cast<std::uint32_t>(ratio) * hd;
            const NSUInteger comp_off =
                static_cast<NSUInteger>(bi) * cnt * sizeof(float);
            encode_copy_f32(cs, sl.comp_kv_state[l], 0,
                            ws_verify_comp_bak_kv[l], comp_off, cnt, false);
            encode_copy_f32(cs, sl.comp_sc_state[l], 0,
                            ws_verify_comp_bak_sc[l], comp_off, cnt, false);
          }
        }
        for (std::size_t m = 0; m < sl.mtp_win_kv_cache.size(); ++m) {
          Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, 0U, vlen, 0U, hd};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_verify_win_ring_copy];
          [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:0];
          [enc setBuffer:ws_verify_mtp_win_bak[m] offset:win_off atIndex:1];
          [enc setBytes:&rp length:sizeof(rp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(vlen, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      cs.end_compute();
      [cb commit];
    }
  }

  void gpu_restore_verify_state_batch(std::span<SlotState *const> bslots,
                                      std::span<const std::uint32_t> sps,
                                      std::span<const std::uint32_t> accepted,
                                      std::uint32_t vlen) const {
    bool any_need = false;
    for (std::size_t bi = 0; bi < bslots.size(); ++bi) {
      if (accepted[bi] + 1U < vlen) {
        any_need = true;
        break;
      }
    }
    if (!any_need) return;
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const std::uint64_t win_slot_stride = 16ULL * hd * sizeof(float);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      ComputeStream cs{cb, nil, queue, false, true, false, 8, {}};
      for (std::size_t bi = 0; bi < bslots.size(); ++bi) {
        if (accepted[bi] + 1U >= vlen) continue;
        SlotState &sl = *bslots[bi];
        const std::uint32_t sp = sps[bi];
        const std::uint32_t idx_begin = accepted[bi] + 1U;
        const std::uint32_t n_restore = vlen - idx_begin;
        const std::uint32_t new_pos = sp + accepted[bi] + 1U;
        const NSUInteger win_off = static_cast<NSUInteger>(bi * win_slot_stride);
        for (std::size_t l = 0; l < sl.win_kv_cache.size(); ++l) {
          Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, idx_begin, vlen, 1U, hd};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_verify_win_ring_copy];
          [enc setBuffer:sl.win_kv_cache[l] offset:0 atIndex:0];
          [enc setBuffer:ws_verify_win_bak[l] offset:win_off atIndex:1];
          [enc setBytes:&rp length:sizeof(rp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(n_restore, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          const std::uint32_t ratio =
              (l < cfg.compress_ratios.size())
                  ? static_cast<std::uint32_t>(cfg.compress_ratios[l])
                  : 0U;
          if (ratio > 1U && sl.comp_kv_state[l] != nil && sl.comp_sc_state[l] != nil) {
            const std::uint32_t rem = new_pos % ratio;
            if (rem > 0U) {
              const NSUInteger bak_off =
                  static_cast<NSUInteger>(bi) * ratio * hd * sizeof(float);
              const NSUInteger cap_off =
                  static_cast<NSUInteger>(bi) * 16ULL * hd * sizeof(float);
              Dsv41VerifyCompReconstructParamsHost cp{hd, ratio, sp, new_pos};
              id<MTLComputeCommandEncoder> cenc = cs.next_compute(false);
              [cenc setComputePipelineState:pso_verify_comp_reconstruct];
              [cenc setBuffer:sl.comp_kv_state[l] offset:0 atIndex:0];
              [cenc setBuffer:sl.comp_sc_state[l] offset:0 atIndex:1];
              [cenc setBuffer:ws_verify_comp_bak_kv[l] offset:bak_off atIndex:2];
              [cenc setBuffer:ws_verify_comp_bak_sc[l] offset:bak_off atIndex:3];
              [cenc setBuffer:ws_comp_verify_kv[l] offset:cap_off atIndex:4];
              [cenc setBuffer:ws_comp_verify_sc[l] offset:cap_off atIndex:5];
              [cenc setBytes:&cp length:sizeof(cp) atIndex:6];
              [cenc dispatchThreadgroups:MTLSizeMake(rem, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          }
        }
        for (std::size_t m = 0; m < sl.mtp_win_kv_cache.size(); ++m) {
          Dsv41VerifyRingCopyParamsHost rp{hd, win, sp, idx_begin, vlen, 1U, hd};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(false);
          [enc setComputePipelineState:pso_verify_win_ring_copy];
          [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:0];
          [enc setBuffer:ws_verify_mtp_win_bak[m] offset:win_off atIndex:1];
          [enc setBytes:&rp length:sizeof(rp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(n_restore, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }
      cs.end_compute();
      [cb commit];
      [cb waitUntilCompleted];
    }
  }

  // Stage S6-D-4: Batched DSpark 3L draft sharing ONE head_w (0.70 GB) read across A slots.
  std::vector<std::vector<std::int32_t>> run_dspark_draft_batch(
      std::span<SlotState *const> dslots,
      std::span<const std::int32_t> seed_tokens,
      std::span<const std::span<const float>> main_hiddens,
      std::span<const std::int32_t> start_positions,
      std::span<const SamplingSpec> sampling_specs,
      std::uint32_t k_out,
      std::vector<std::vector<float>> *out_confs = nullptr) {
    const std::size_t A = dslots.size();
    std::vector<std::vector<std::int32_t>> out_ids(A);
    if (out_confs != nullptr) out_confs->assign(A, {});
    if (A == 0U || k_out == 0U) return out_ids;
    const std::uint32_t blk = static_cast<std::uint32_t>(cfg.dspark_block_size);
    k_out = std::min(k_out, blk);
    const std::uint32_t dim = static_cast<std::uint32_t>(cfg.hidden_size);
    const std::uint32_t hc = static_cast<std::uint32_t>(cfg.hc_mult);
    const std::uint32_t n_heads = static_cast<std::uint32_t>(cfg.num_attention_heads);
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t rd = static_cast<std::uint32_t>(cfg.qk_rope_head_dim);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const std::uint32_t n_tgt = static_cast<std::uint32_t>(
        std::max<std::size_t>(1, cfg.dspark_target_layer_ids.size()));
    const std::uint32_t m_rank = static_cast<std::uint32_t>(cfg.dspark_markov_rank);
    const std::uint32_t dspark_exp = static_cast<std::uint32_t>(
        cfg.dspark_n_routed_experts > 0 ? cfg.dspark_n_routed_experts
                                        : cfg.n_routed_experts);
    const std::uint32_t dspark_topk = static_cast<std::uint32_t>(
        cfg.dspark_num_experts_per_tok > 0 ? cfg.dspark_num_experts_per_tok
                                           : cfg.num_experts_per_tok);
    const std::uint32_t tot_k_rows = static_cast<std::uint32_t>(A) * k_out;
    allocate_workspace(std::max(blk, tot_k_rows), std::max(64U, win + blk),
                       tot_k_rows);

    bool all_greedy = true;
    for (std::size_t a = 0; a < A; ++a) {
      if (sampling_specs[a].temperature > 0.0F) all_greedy = false;
      std::int32_t *sp_ptr = reinterpret_cast<std::int32_t *>(
          static_cast<std::uint8_t *>([ws_mtp_seed_tok contents]) + a * 256U);
      *sp_ptr = seed_tokens[a];
    }
    std::vector<std::uint32_t> k_idxs(k_out);
    std::iota(k_idxs.begin(), k_idxs.end(), 0U);
    std::memcpy([ws_row_indices contents], k_idxs.data(),
                k_out * sizeof(std::uint32_t));

    const bool use_zero_copy_attn =
        (hd == 512U) && ((n_heads & 3U) == 0U) && !row_exact_mode &&
        !disable_fast_csa2;
    const bool use_fused_markov =
        mtp_markov_head.is_q8() && (m_rank >= 64U) && (m_rank <= 256U) &&
        ((m_rank & 63U) == 0U) && !row_exact_mode &&
        (static_cast<std::uint32_t>(cfg.vocab_size) <= 262144U);
    const bool use_concurrent = !disable_fused_hc && !row_exact_mode;
    const std::uint32_t pk_m = static_cast<std::uint32_t>(
        mtp_markov_head.padded_k > 0 ? mtp_markov_head.padded_k
                                     : align_up(m_rank, 64U));
    const std::uint32_t vocab_u = static_cast<std::uint32_t>(cfg.vocab_size);
    constexpr std::uint32_t kRowsPerTg = 64U;
    const std::uint32_t num_tgs = (vocab_u + kRowsPerTg - 1U) / kRowsPerTg;
    const bool mtp_fuse_hc =
        !disable_fused_hc && ((dim & 3U) == 0U) && (dim <= 5120U) && (hc <= 8U);

    // Stage 1: run 3L MTP sequentially per slot into ws_mtp_batch_x_norm, then ONE shared head_w.
    // Note: ws_token_ids & ws_main_hidden are shared CPU buffers, so commit per slot if >1 unseeded/diff tokens.
    for (std::size_t a = 0; a < A; ++a) {
      SlotState &sl = *dslots[a];
      const std::int32_t start_pos = start_positions[a];
      const bool kv_already_seeded =
          (sl.mtp_kv_seeded_pos == start_pos) && !row_exact_mode;
      if (!kv_already_seeded) {
        std::memcpy([ws_main_hidden contents], main_hiddens[a].data(),
                    n_tgt * dim * sizeof(float));
      }
      std::vector<std::int32_t> draft_in(blk, cfg.dspark_noise_token_id);
      draft_in[0] = seed_tokens[a];
      std::memcpy([ws_token_ids contents], draft_in.data(),
                  blk * sizeof(std::int32_t));
      const std::uint32_t n_win_vis =
          std::min<std::uint32_t>(win, static_cast<std::uint32_t>(start_pos + 1));
      const std::uint32_t d_topk_len = n_win_vis + blk;
      if (!use_zero_copy_attn) {
        std::vector<std::int32_t> topk_idx(blk * d_topk_len);
        for (std::uint32_t k = 0; k < blk; ++k) {
          for (std::uint32_t wi = 0; wi < n_win_vis; ++wi)
            topk_idx[k * d_topk_len + wi] = static_cast<std::int32_t>(wi);
          for (std::uint32_t bi = 0; bi < blk; ++bi)
            topk_idx[k * d_topk_len + n_win_vis + bi] =
                static_cast<std::int32_t>(win + bi);
        }
        std::memcpy([ws_mtp_topk contents], topk_idx.data(),
                    topk_idx.size() * sizeof(std::int32_t));
      }
      h_stream_idx = 0;
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        ComputeStream cs{cb, nil, queue, false, use_concurrent, false, 8, {}};
        if (!kv_already_seeded) {
          encode_linear(cs, ws_main_hidden, mtp_main_proj, ws_x_in, 1U);
          encode_rmsnorm(cs, ws_x_in, mtp_main_norm, ws_mtp_main_x, 1U, dim,
                         static_cast<float>(cfg.rms_norm_eps));
        }
        if (embed_w.is_q8()) {
          const std::uint32_t pk = static_cast<std::uint32_t>(
              embed_w.padded_k > 0 ? embed_w.padded_k : align_up(dim, 64U));
          Dsv41EmbedParamsHost ep{blk, dim, pk, hc, 1U};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(!kv_already_seeded);
          [enc setComputePipelineState:pso_embed_q8];
          set_plane(enc, embed_w.p0, 0);
          set_plane(enc, embed_w.p1, 1);
          set_plane(enc, embed_w.p2, 2);
          [enc setBuffer:ws_token_ids offset:0 atIndex:3];
          [enc setBuffer:cur_h_stream() offset:0 atIndex:4];
          [enc setBuffer:ws_pre_mix offset:0 atIndex:5];
          [enc setBytes:&ep length:sizeof(ep) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, blk, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
          Dsv41EmbedDirectParamsHost ep{blk, dim, hc, embed_w.is_f32() ? 1U : 0U, 1U};
          id<MTLComputeCommandEncoder> enc = cs.next_compute(!kv_already_seeded);
          [enc setComputePipelineState:pso_embed_direct];
          set_plane(enc, embed_w.p0, 0);
          [enc setBuffer:ws_token_ids offset:0 atIndex:1];
          [enc setBuffer:cur_h_stream() offset:0 atIndex:2];
          [enc setBuffer:ws_pre_mix offset:0 atIndex:3];
          [enc setBytes:&ep length:sizeof(ep) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((dim + 63U) / 64U, blk, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        bool mtp_skip_attn_collapse = false;
        bool mtp_final_norm_done = false;
        for (std::size_t m = 0; m < mtp_layers.size(); ++m) {
          const auto &lw = mtp_layers[m];
          if (!mtp_skip_attn_collapse) {
            encode_hc_collapse_norm(cs, lw.attn_norm, blk);
          }
          mtp_skip_attn_collapse = false;
          encode_hc_pre(cs, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                        lw.attn_norm, blk);
          if (!kv_already_seeded) {
            encode_linear(cs, ws_mtp_main_x, lw.wkv, ws_kva, 1U);
            encode_rmsnorm(cs, ws_kva, lw.kv_norm, ws_kv_chunk, 1U, hd,
                           static_cast<float>(cfg.rms_norm_eps));
            encode_rope(cs, ws_kv_chunk, false, 1U, 1U, 1U, hd,
                        static_cast<std::uint32_t>(start_pos), false);
            Dsv41WindowKvWriteParamsHost wp{
                1U, 1U, hd, win, static_cast<std::uint32_t>(start_pos), hd};
            id<MTLComputeCommandEncoder> enc = cs.next_compute();
            [enc setComputePipelineState:pso_win_kv_write];
            [enc setBuffer:ws_kv_chunk offset:0 atIndex:0];
            [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((hd + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
          const std::uint32_t draft_sp = static_cast<std::uint32_t>(start_pos + 1);
          encode_linear(cs, ws_x_norm, lw.wq_a, ws_qa, blk);
          encode_linear(cs, ws_x_norm, lw.wkv, ws_kva, blk, 1U, 1.0F,
                        lw.wkv.is_mivfp4());
          encode_rmsnorm(cs, ws_qa, lw.q_norm, ws_qr, blk,
                         static_cast<std::uint32_t>(cfg.q_lora_rank),
                         static_cast<float>(cfg.rms_norm_eps), true);
          encode_rmsnorm(cs, ws_kva, lw.kv_norm, ws_kv_chunk, blk, hd,
                         static_cast<float>(cfg.rms_norm_eps), false);
          if (use_concurrent && lw.wq_b.is_mivfp4()) {
            encode_linear_fwht64_only(cs, ws_qr, lw.wq_b, ws_rot_buf, blk, true);
            encode_rope(cs, ws_kv_chunk, false, 1U, blk, 1U, hd, draft_sp, false,
                        nil, 0, false);
            encode_linear_mivfp4_post_fwht(cs, ws_rot_buf, lw.wq_b, ws_q, blk,
                                           true);
          } else {
            encode_linear(cs, ws_qr, lw.wq_b, ws_q, blk);
            encode_rope(cs, ws_kv_chunk, false, 1U, blk, 1U, hd, draft_sp, false,
                        nil, 0, false);
          }
          encode_rope(cs, ws_q, false, 1U, blk, n_heads, hd, draft_sp, false, nil,
                      0, true);
          if (use_zero_copy_attn) {
            const std::uint32_t total_keys = n_win_vis + blk;
            std::uint32_t num_splits = (total_keys <= 64U) ? 4U : 8U;
            num_splits = std::max(1U, std::min(num_splits, total_keys));
            num_splits = std::min(num_splits, 16U);
            Dsv41Csa2SplitKvParamsHost sp_skv{
                .bsz = 1U,
                .seq_len = blk,
                .heads = n_heads,
                .head_dim = hd,
                .rope_dim = rd,
                .win_size = win,
                .start_pos = draft_sp,
                .comp_k = n_win_vis,
                .max_compress_len = 0U,
                .is_fp4 = 0U,
                .record_bytes = 0U,
                .disable_sink = 0U,
                .inverse_rope = 1U,
                .num_splits = num_splits,
                .softmax_scale = 1.0F / std::sqrt(static_cast<float>(hd)),
            };
            {
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_mtp_mqa_splitkv];
              [enc setBuffer:ws_q offset:0 atIndex:0];
              [enc setBuffer:sl.mtp_win_kv_cache[m] offset:0 atIndex:1];
              [enc setBuffer:ws_kv_chunk offset:0 atIndex:2];
              [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:3];
              [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:4];
              [enc setBytes:&sp_skv length:sizeof(sp_skv) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(blk * (n_heads >> 2U),
                                                    num_splits, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_csa2_mqa_reduce];
              [enc setBuffer:ws_csa2_split_lse offset:0 atIndex:0];
              [enc setBuffer:ws_csa2_split_acc offset:0 atIndex:1];
              set_plane(enc, lw.attn_sink.p0, 2);
              [enc setBuffer:inv_freq_std_buf offset:0 atIndex:3];
              [enc setBuffer:ws_attn_out offset:0 atIndex:4];
              [enc setBytes:&sp_skv length:sizeof(sp_skv) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(blk * n_heads, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
          } else {
            encode_copy_f32(cs, sl.mtp_win_kv_cache[m], 0, ws_mtp_kv_cat, 0,
                            win * hd);
            encode_copy_f32(cs, ws_kv_chunk, 0, ws_mtp_kv_cat,
                            static_cast<NSUInteger>(win) * hd * sizeof(float),
                            blk * hd);
            struct SparseParamsHost {
              std::uint32_t bsz, seq_len, heads, d, kv_len, topk;
              float softmax_scale;
              std::uint32_t disable_attn_sink;
            } sp_a{1U, blk, n_heads, hd, win + blk, d_topk_len,
                   1.0F / std::sqrt(static_cast<float>(hd)), 0U};
            {
              id<MTLComputePipelineState> pso_sp = ensure_sparse_attn_pso();
              id<MTLComputeCommandEncoder> enc = cs.next_compute();
              [enc setComputePipelineState:pso_sp];
              [enc setBuffer:ws_q offset:0 atIndex:0];
              [enc setBuffer:ws_mtp_kv_cat offset:0 atIndex:1];
              set_plane(enc, lw.attn_sink.p0, 2);
              [enc setBuffer:ws_mtp_topk offset:0 atIndex:3];
              [enc setBuffer:ws_attn_out offset:0 atIndex:4];
              [enc setBytes:&sp_a length:sizeof(sp_a) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(blk * n_heads, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            encode_rope(cs, ws_attn_out, false, 1U, blk, n_heads, hd, draft_sp, true);
          }
          encode_linear(cs, ws_attn_out, lw.wo_a, ws_wo_a_out, blk,
                        static_cast<std::uint32_t>(cfg.o_groups));
          encode_linear(cs, ws_wo_a_out, lw.wo_b, ws_x_sub, blk);
          if (mtp_fuse_hc) {
            encode_hc_post_collapse_rmsnorm(cs, ws_x_sub, nil, lw.ffn_norm, blk);
          } else {
            encode_hc_post_safe(cs, ws_x_sub, blk);
            encode_hc_collapse_norm(cs, lw.ffn_norm, blk);
          }
          encode_hc_pre(cs, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        lw.ffn_norm, blk);
          encode_block_moe(cs, lw, blk, dspark_exp, dspark_topk, nullptr, false, 0U);
          if (mtp_fuse_hc) {
            if (m + 1 < mtp_layers.size()) {
              encode_hc_post_collapse_rmsnorm(cs, ws_x_sub, nil,
                                              mtp_layers[m + 1].attn_norm, blk);
              mtp_skip_attn_collapse = true;
            } else {
              encode_hc_post_collapse_rmsnorm(cs, ws_x_sub, nil, mtp_final_norm,
                                              blk);
              mtp_final_norm_done = true;
            }
          } else {
            encode_hc_post_safe(cs, ws_x_sub, blk);
          }
        }
        if (!mtp_final_norm_done) {
          encode_hc_collapse_norm(cs, mtp_final_norm, blk);
        }
        // Copy first k_out normalized rows into ws_mtp_batch_x_norm[a * k_out ..]
        encode_copy_f32(cs, ws_x_norm, 0, ws_mtp_batch_x_norm,
                        static_cast<NSUInteger>(a) * k_out * dim * sizeof(float),
                        k_out * dim, true);
        cs.end_compute();
        [cb commit];
        if (a + 1U < A) {
          [cb waitUntilCompleted];
        } else {
          // Shared head_w + greedy Markov all in the last command buffer
          @autoreleasepool {
            id<MTLCommandBuffer> cb_h = [queue commandBuffer];
            ComputeStream csh{cb_h, nil, queue, false, use_concurrent, false, 8, {}};
            encode_linear(csh, ws_mtp_batch_x_norm, head_w, ws_logits_f32, tot_k_rows);
            if (all_greedy) {
              for (std::size_t sa = 0; sa < A; ++sa) {
                const NSUInteger slot_off_256 = static_cast<NSUInteger>(sa) * 256U;
                const NSUInteger base_logits_off =
                    static_cast<NSUInteger>(sa) * k_out * vocab_u * sizeof(float);
                for (std::uint32_t i = 0; i < k_out; ++i) {
                  {
                    Dsv41MarkovGatherParamsHost mgp{m_rank, pk_m, i};
                    id<MTLComputeCommandEncoder> enc = csh.next_compute(true);
                    [enc setComputePipelineState:pso_markov_gather];
                    set_plane(enc, mtp_markov_embed.p0, 0);
                    set_plane(enc, mtp_markov_embed.p1, 1);
                    set_plane(enc, mtp_markov_embed.p2, 2);
                    [enc setBuffer:ws_mtp_seed_tok offset:slot_off_256 atIndex:3];
                    [enc setBuffer:ws_mtp_draft_toks offset:slot_off_256 atIndex:4];
                    [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:5];
                    [enc setBytes:&mgp length:sizeof(mgp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((m_rank + 63U) / 64U, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                  }
                  if (use_fused_markov) {
                    Dsv41MarkovHeadPartParamsHost mp{
                        vocab_u, m_rank, pk_m, pk_m >> 6U, i, kRowsPerTg, 0U, 1U};
                    {
                      id<MTLComputeCommandEncoder> enc = csh.next_compute(true);
                      [enc setComputePipelineState:pso_markov_head_add_argmax_part];
                      [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:0];
                      set_plane(enc, mtp_markov_head.p0, 1);
                      set_plane(enc, mtp_markov_head.p1, 2);
                      set_plane(enc, mtp_markov_head.p2, 3);
                      [enc setBuffer:ws_logits_f32 offset:base_logits_off atIndex:4];
                      [enc setBuffer:ws_logits_bf16 offset:0 atIndex:5];
                      [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:6];
                      [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:7];
                      [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:8];
                      [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                      [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    {
                      Dsv41MarkovArgmaxReduceParamsHost rp{num_tgs, i, 1U};
                      id<MTLComputeCommandEncoder> enc = csh.next_compute(true);
                      [enc setComputePipelineState:pso_markov_argmax_reduce];
                      [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:0];
                      [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:1];
                      [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:2];
                      [enc setBuffer:ws_mtp_draft_toks offset:slot_off_256 atIndex:3];
                      [enc setBuffer:ws_mtp_conf_out offset:slot_off_256 atIndex:4];
                      [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                  } else {
                    encode_linear(csh, ws_mtp_markov_cur, mtp_markov_head,
                                  ws_mtp_markov_logits, 1U);
                    Dsv41MarkovAddArgmaxParamsHost map{vocab_u, i, 0U, 1U, 1U};
                    id<MTLComputeCommandEncoder> enc = csh.next_compute(true);
                    [enc setComputePipelineState:pso_markov_add_argmax];
                    [enc setBuffer:ws_logits_f32 offset:base_logits_off atIndex:0];
                    [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:1];
                    [enc setBuffer:ws_logits_bf16 offset:0 atIndex:2];
                    [enc setBuffer:ws_mtp_draft_toks offset:slot_off_256 atIndex:3];
                    [enc setBuffer:ws_mtp_conf_out offset:slot_off_256 atIndex:4];
                    [enc setBytes:&map length:sizeof(map) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                  }
                }
              }
            }
            csh.end_compute();
            [cb_h commit];
            [cb_h waitUntilCompleted];
          }
        }
      }
    }

    if (all_greedy) {
      for (std::size_t a = 0; a < A; ++a) {
        out_ids[a].resize(k_out);
        const auto *dp = reinterpret_cast<const std::int32_t *>(
            static_cast<const std::uint8_t *>([ws_mtp_draft_toks contents]) + a * 256U);
        std::memcpy(out_ids[a].data(), dp, k_out * sizeof(std::int32_t));
        if (out_confs != nullptr) {
          (*out_confs)[a].resize(k_out);
          const auto *cp = reinterpret_cast<const float *>(
              static_cast<const std::uint8_t *>([ws_mtp_conf_out contents]) + a * 256U);
          std::memcpy((*out_confs)[a].data(), cp, k_out * sizeof(float));
        }
      }
      return out_ids;
    }

    // Non-greedy: batched Markov + ONE PositionKeyedSampler per draft step i
    for (std::size_t a = 0; a < A; ++a) {
      out_ids[a].resize(k_out);
      if (out_confs != nullptr) (*out_confs)[a].assign(k_out, 0.0F);
    }
    const bool need_conf = (out_confs != nullptr);
    for (std::uint32_t i = 0; i < k_out; ++i) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        ComputeStream cs{cb, nil, queue, false, use_concurrent, false, 8, {}};
        for (std::size_t a = 0; a < A; ++a) {
          const NSUInteger slot_off_256 = static_cast<NSUInteger>(a) * 256U;
          const NSUInteger base_logits_off =
              static_cast<NSUInteger>(a) * k_out * vocab_u * sizeof(float);
          const NSUInteger bf16_off =
              static_cast<NSUInteger>(a) * vocab_u * sizeof(std::uint16_t);
          {
            Dsv41MarkovGatherParamsHost mgp{m_rank, pk_m, i};
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_markov_gather];
            set_plane(enc, mtp_markov_embed.p0, 0);
            set_plane(enc, mtp_markov_embed.p1, 1);
            set_plane(enc, mtp_markov_embed.p2, 2);
            [enc setBuffer:ws_mtp_seed_tok offset:slot_off_256 atIndex:3];
            [enc setBuffer:ws_mtp_draft_toks offset:slot_off_256 atIndex:4];
            [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:5];
            [enc setBytes:&mgp length:sizeof(mgp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((m_rank + 63U) / 64U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          }
          if (use_fused_markov) {
            Dsv41MarkovHeadPartParamsHost mp{
                vocab_u, m_rank, pk_m, pk_m >> 6U, i, kRowsPerTg, 1U, need_conf ? 1U : 0U};
            {
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_markov_head_add_argmax_part];
              [enc setBuffer:ws_mtp_markov_cur offset:0 atIndex:0];
              set_plane(enc, mtp_markov_head.p0, 1);
              set_plane(enc, mtp_markov_head.p1, 2);
              set_plane(enc, mtp_markov_head.p2, 3);
              [enc setBuffer:ws_logits_f32 offset:base_logits_off atIndex:4];
              [enc setBuffer:ws_logits_bf16 offset:bf16_off atIndex:5];
              [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:6];
              [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:7];
              [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:8];
              [enc setBytes:&mp length:sizeof(mp) atIndex:9];
              [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (need_conf) {
              Dsv41MarkovArgmaxReduceParamsHost rp{num_tgs, i, 0U};
              id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
              [enc setComputePipelineState:pso_markov_argmax_reduce];
              [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:0];
              [enc setBuffer:ws_mtp_markov_logits offset:16384 atIndex:1];
              [enc setBuffer:ws_mtp_markov_logits offset:32768 atIndex:2];
              [enc setBuffer:ws_mtp_draft_toks offset:slot_off_256 atIndex:3];
              [enc setBuffer:ws_mtp_conf_out offset:slot_off_256 atIndex:4];
              [enc setBytes:&rp length:sizeof(rp) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          } else {
            encode_linear(cs, ws_mtp_markov_cur, mtp_markov_head,
                          ws_mtp_markov_logits, 1U);
            Dsv41MarkovAddArgmaxParamsHost map{vocab_u, i, 1U, need_conf ? 1U : 0U, 0U};
            id<MTLComputeCommandEncoder> enc = cs.next_compute(true);
            [enc setComputePipelineState:pso_markov_add_argmax];
            [enc setBuffer:ws_logits_f32 offset:base_logits_off atIndex:0];
            [enc setBuffer:ws_mtp_markov_logits offset:0 atIndex:1];
            [enc setBuffer:ws_logits_bf16 offset:bf16_off atIndex:2];
            [enc setBuffer:ws_mtp_draft_toks offset:slot_off_256 atIndex:3];
            [enc setBuffer:ws_mtp_conf_out offset:slot_off_256 atIndex:4];
            [enc setBytes:&map length:sizeof(map) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
        cs.end_compute();
        [cb commit];
        [cb waitUntilCompleted];
      }
      std::vector<PositionSamplingRow> prows(A);
      for (std::size_t a = 0; a < A; ++a) {
        const auto &sp = sampling_specs[a];
        PositionSamplingRow row{};
        row.seed = sp.seed;
        row.position = static_cast<std::uint64_t>(start_positions[a]) + 2ULL + i;
        row.purpose = target_sampling_purpose;
        row.temperature = sp.temperature;
        row.top_p = sp.top_p;
        row.min_p = sp.min_p;
        row.top_k = static_cast<std::uint32_t>(std::max(0, sp.top_k));
        row.valid = 1U;
        prows[a] = row;
      }
      const auto sampled = sample_batch_from_gpu_bf16_logits(prows);
      for (std::size_t a = 0; a < A; ++a) {
        out_ids[a][i] = sampled[a];
        auto *dp = reinterpret_cast<std::int32_t *>(
            static_cast<std::uint8_t *>([ws_mtp_draft_toks contents]) + a * 256U);
        dp[i] = sampled[a];
        if (need_conf) {
          const auto *cp = reinterpret_cast<const float *>(
              static_cast<const std::uint8_t *>([ws_mtp_conf_out contents]) + a * 256U);
          (*out_confs)[a][i] = cp[i];
        }
      }
    }
    return out_ids;
  }

  [[nodiscard]] std::string nvme_compat_id() const {
    return "dsv41_ced_v2:" + std::to_string(cfg.num_hidden_layers) + ":" +
           std::to_string(cfg.hidden_size) + ":" +
           (use_fp4_compress_kv ? "fp4" : "bf16") + ":" +
           (can_ced_prefill() ? ("ced" + std::to_string(ced_tail_len())) : "noced");
  }

  std::vector<std::byte> serialize_slot_snapshot(const SlotState &sl) const {
    if (!sl.allocated || sl.cur_pos <= 0 ||
        sl.kv_tokens.size() != static_cast<std::size_t>(sl.cur_pos)) {
      return {};
    }
    const std::uint32_t cur_p = static_cast<std::uint32_t>(sl.cur_pos);
    const std::uint32_t win = static_cast<std::uint32_t>(cfg.sliding_window);
    const std::uint32_t hd = static_cast<std::uint32_t>(cfg.head_dim);
    const std::uint32_t n_win = std::min(cur_p, win);
    if (cur_p < sl.decoder_win_valid_from + n_win) {
      return {};
    }
    const std::uint32_t L = static_cast<std::uint32_t>(sl.win_kv_cache.size());
    const std::uint32_t n_mtp = static_cast<std::uint32_t>(sl.mtp_win_kv_cache.size());

    std::vector<std::byte> blob;
    auto append_raw = [&](const void *p, std::size_t n) {
      const auto *bp = static_cast<const std::byte *>(p);
      blob.insert(blob.end(), bp, bp + n);
    };
    const std::uint32_t magic = 0x44533432U; // "DS42" (CED-versioned)
    const std::uint32_t ced_tag = expected_ced_ver_tag();
    const std::uint32_t win_floor = sl.decoder_win_valid_from;
    append_raw(&magic, 4);
    append_raw(&ced_tag, 4);
    append_raw(&win_floor, 4);
    append_raw(&cur_p, 4);
    append_raw(&win, 4);
    append_raw(&hd, 4);
    append_raw(&compress_record_bytes, 4);
    append_raw(&L, 4);
    append_raw(&n_mtp, 4);

    const std::size_t win_row_bytes = static_cast<std::size_t>(hd) * sizeof(float);
    for (std::uint32_t l = 0; l < L; ++l) {
      const float *w_ptr =
          static_cast<const float *>([sl.win_kv_cache[l] contents]);
      for (std::uint32_t k = 0; k < n_win; ++k) {
        const std::uint32_t pos = cur_p - n_win + k;
        const std::uint32_t slot = pos % win;
        append_raw(w_ptr + static_cast<std::size_t>(slot) * hd, win_row_bytes);
      }
      const std::int32_t ratio =
          (l < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 0;
      if (kv_owner_layer[l] == static_cast<std::int32_t>(l) && ratio > 0) {
        const std::uint32_t comp_len = cur_p / static_cast<std::uint32_t>(ratio);
        const std::size_t cbytes =
            static_cast<std::size_t>(comp_len) * compress_record_bytes;
        if (cbytes > 0 && sl.compress_kv_cache[l] != nil) {
          append_raw([sl.compress_kv_cache[l] contents], cbytes);
        }
        if (ratio > 1 && sl.comp_kv_state[l] != nil && sl.comp_sc_state[l] != nil) {
          const std::size_t st_bytes = static_cast<std::size_t>(ratio) * win_row_bytes;
          append_raw([sl.comp_kv_state[l] contents], st_bytes);
          append_raw([sl.comp_sc_state[l] contents], st_bytes);
        }
        if (sl.index_k_cache[l] != nil && comp_len > 0) {
          const std::size_t ik_bytes =
              static_cast<std::size_t>(comp_len) * cfg.index_head_dim *
              sizeof(std::uint16_t);
          append_raw([sl.index_k_cache[l] contents], ik_bytes);
        }
      }
    }
    for (std::uint32_t m = 0; m < n_mtp; ++m) {
      const float *mp =
          static_cast<const float *>([sl.mtp_win_kv_cache[m] contents]);
      for (std::uint32_t k = 0; k < n_win; ++k) {
        const std::uint32_t pos = cur_p - n_win + k;
        const std::uint32_t slot = pos % win;
        append_raw(mp + static_cast<std::size_t>(slot) * hd, win_row_bytes);
      }
    }
    const std::size_t eng_n =
        std::min<std::size_t>(cur_p, sl.engram_token_cache.size());
    const std::uint32_t eng_u = static_cast<std::uint32_t>(eng_n);
    append_raw(&eng_u, 4);
    if (eng_u > 0) {
      append_raw(sl.engram_token_cache.data(), eng_u * sizeof(std::int64_t));
    }
    return blob;
  }

  bool deserialize_slot_snapshot(SlotState &sl, std::span<const std::byte> sp,
                                 std::span<const std::int32_t> tokens) {
    if (sp.size() < 36U) {
      return false;
    }
    std::size_t off = 0;
    auto read_raw = [&](void *dst, std::size_t n) -> bool {
      if (off + n > sp.size()) return false;
      std::memcpy(dst, sp.data() + off, n);
      off += n;
      return true;
    };
    std::uint32_t magic = 0, ced_tag = 0, win_floor = 0;
    std::uint32_t cur_p = 0, win = 0, hd = 0, rec_b = 0, L = 0, n_mtp = 0;
    if (!read_raw(&magic, 4) || magic != 0x44533432U ||
        !read_raw(&ced_tag, 4) || ced_tag != expected_ced_ver_tag() ||
        !read_raw(&win_floor, 4) ||
        !read_raw(&cur_p, 4) || !read_raw(&win, 4) || !read_raw(&hd, 4) ||
        !read_raw(&rec_b, 4) || !read_raw(&L, 4) || !read_raw(&n_mtp, 4)) {
      return false;
    }
    ensure_slot_allocated(sl);
    if (win != static_cast<std::uint32_t>(cfg.sliding_window) ||
        hd != static_cast<std::uint32_t>(cfg.head_dim) ||
        rec_b != compress_record_bytes ||
        L != sl.win_kv_cache.size() ||
        n_mtp != sl.mtp_win_kv_cache.size() ||
        cur_p != tokens.size() ||
        cur_p < win_floor + std::min(cur_p, win)) {
      return false;
    }
    reset_slot(sl);
    sl.decoder_win_valid_from = win_floor;
    const std::uint32_t n_win = std::min(cur_p, win);
    const std::size_t win_row_bytes = static_cast<std::size_t>(hd) * sizeof(float);
    for (std::uint32_t l = 0; l < L; ++l) {
      float *w_ptr = static_cast<float *>([sl.win_kv_cache[l] contents]);
      for (std::uint32_t k = 0; k < n_win; ++k) {
        const std::uint32_t pos = cur_p - n_win + k;
        const std::uint32_t slot = pos % win;
        if (!read_raw(w_ptr + static_cast<std::size_t>(slot) * hd, win_row_bytes)) {
          reset_slot(sl);
          return false;
        }
      }
      const std::int32_t ratio =
          (l < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 0;
      if (kv_owner_layer[l] == static_cast<std::int32_t>(l) && ratio > 0) {
        const std::uint32_t comp_len = cur_p / static_cast<std::uint32_t>(ratio);
        const std::size_t cbytes =
            static_cast<std::size_t>(comp_len) * compress_record_bytes;
        if (cbytes > 0 && sl.compress_kv_cache[l] != nil &&
            !read_raw([sl.compress_kv_cache[l] contents], cbytes)) {
          reset_slot(sl);
          return false;
        }
        if (ratio > 1 && sl.comp_kv_state[l] != nil && sl.comp_sc_state[l] != nil) {
          const std::size_t st_bytes = static_cast<std::size_t>(ratio) * win_row_bytes;
          if (!read_raw([sl.comp_kv_state[l] contents], st_bytes) ||
              !read_raw([sl.comp_sc_state[l] contents], st_bytes)) {
            reset_slot(sl);
            return false;
          }
        }
        if (sl.index_k_cache[l] != nil && comp_len > 0) {
          const std::size_t ik_bytes =
              static_cast<std::size_t>(comp_len) * cfg.index_head_dim *
              sizeof(std::uint16_t);
          if (!read_raw([sl.index_k_cache[l] contents], ik_bytes)) {
            reset_slot(sl);
            return false;
          }
        }
      }
    }
    for (std::uint32_t m = 0; m < n_mtp; ++m) {
      float *mp = static_cast<float *>([sl.mtp_win_kv_cache[m] contents]);
      for (std::uint32_t k = 0; k < n_win; ++k) {
        const std::uint32_t pos = cur_p - n_win + k;
        const std::uint32_t slot = pos % win;
        if (!read_raw(mp + static_cast<std::size_t>(slot) * hd, win_row_bytes)) {
          reset_slot(sl);
          return false;
        }
      }
    }
    std::uint32_t eng_u = 0;
    if (!read_raw(&eng_u, 4)) {
      reset_slot(sl);
      return false;
    }
    if (eng_u > 0 && eng_u <= sl.engram_token_cache.size() &&
        !read_raw(sl.engram_token_cache.data(), eng_u * sizeof(std::int64_t))) {
      reset_slot(sl);
      return false;
    }
    sl.cur_pos = static_cast<std::int32_t>(cur_p);
    sl.mtp_kv_seeded_pos = -1;
    sl.kv_tokens.assign(tokens.begin(), tokens.end());
    return true;
  }

  void write_snapshot_to_nvme(std::uint64_t key,
                              const std::vector<std::int32_t> &tokens,
                              std::vector<std::byte> blob) {
    if (nvme_tier == nullptr || tokens.empty() || blob.empty()) {
      return;
    }
    std::vector<std::uint32_t> u32_toks(tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      u32_toks[i] = static_cast<std::uint32_t>(tokens[i]);
    }
    NvmeSessionCheckpointData ck{};
    ck.execution_identity = nvme_compat_id();
    ck.prompt_hash = key;
    ck.position = static_cast<std::uint32_t>(tokens.size());
    ck.active_kv_tokens = static_cast<std::uint32_t>(tokens.size());
    ck.kv_page_bytes = blob.size();
    ck.rope_scaling_mode = RopeScalingMode::off;
    ck.rope_yarn_factor = 1.0;
    ck.prompt_tokens = std::move(u32_toks);
    ck.kv_pages_blob = std::move(blob);
    if (nvme_tier->write_session(key, ck)) {
      nvme_offloaded_bytes.fetch_add(ck.kv_page_bytes, std::memory_order_relaxed);
      auto it = std::find_if(nvme_checkpoints.begin(), nvme_checkpoints.end(),
                             [key](const NvmeSlotRecord &r) {
                               return r.session_key == key;
                             });
      if (it == nvme_checkpoints.end()) {
        if (nvme_checkpoints.size() >= 64U) {
          nvme_checkpoints.erase(nvme_checkpoints.begin());
        }
        nvme_checkpoints.push_back(NvmeSlotRecord{key, tokens});
      }
    }
  }

  [[nodiscard]] std::uint64_t compute_snapshot_key(
      std::span<const std::int32_t> tokens) const {
    std::vector<std::uint32_t> u32_toks(tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      u32_toks[i] = static_cast<std::uint32_t>(tokens[i]);
    }
    return NvmeKvTier::compute_content_session_key(nvme_compat_id(), u32_toks);
  }

  [[nodiscard]] std::uint64_t prefix_cache_warm_bytes() const noexcept {
    return (prefix_cache_used_bytes_val > prefix_cache_pinned_bytes_val)
               ? (prefix_cache_used_bytes_val - prefix_cache_pinned_bytes_val)
               : 0ULL;
  }

  [[nodiscard]] bool has_exact_prefix_snapshot(
      std::span<const std::int32_t> tokens) const {
    if (tokens.empty()) return false;
    for (const auto &e : prefix_snapshots) {
      if (e.tokens.size() == tokens.size() &&
          std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) {
        return true;
      }
    }
    return false;
  }

  void store_snapshot_from_slot(const SlotState &sl, bool pin) {
    if (!sl.allocated || sl.cur_pos <= 0 ||
        sl.kv_tokens.size() != static_cast<std::size_t>(sl.cur_pos)) {
      return;
    }
    const std::uint64_t key = compute_snapshot_key(sl.kv_tokens);
    std::vector<std::byte> blob = serialize_slot_snapshot(sl);
    if (blob.empty()) {
      return;
    }
    const std::size_t blob_sz = blob.size();
    std::scoped_lock lock(state_mu);
    auto existing = std::find_if(
        prefix_snapshots.begin(), prefix_snapshots.end(),
        [key](const PrefixSnapshotEntry &e) { return e.key == key; });
    if (existing != prefix_snapshots.end()) {
      existing->last_use_seq = ++prefix_cache_clock;
      if (pin && !existing->pinned) {
        existing->pinned = true;
        prefix_cache_pinned_bytes_val += existing->blob.size();
      }
      return;
    }
    if (blob_sz > prefix_cache_budget_bytes) {
      if (nvme_tier != nullptr) {
        write_snapshot_to_nvme(key, sl.kv_tokens, std::move(blob));
      }
      return;
    }
    while (prefix_cache_used_bytes_val + blob_sz > prefix_cache_budget_bytes) {
      auto victim = prefix_snapshots.end();
      for (auto it = prefix_snapshots.begin(); it != prefix_snapshots.end(); ++it) {
        if (it->pinned) continue;
        if (victim == prefix_snapshots.end() ||
            it->last_use_seq < victim->last_use_seq) {
          victim = it;
        }
      }
      if (victim == prefix_snapshots.end()) {
        break;
      }
      const std::size_t vsz = victim->blob.size();
      if (nvme_tier != nullptr) {
        write_snapshot_to_nvme(victim->key, victim->tokens,
                               std::move(victim->blob));
      }
      prefix_cache_used_bytes_val =
          (prefix_cache_used_bytes_val >= vsz)
              ? (prefix_cache_used_bytes_val - vsz)
              : 0ULL;
      prefix_snapshots.erase(victim);
    }
    if (prefix_cache_used_bytes_val + blob_sz <= prefix_cache_budget_bytes) {
      prefix_cache_used_bytes_val += blob_sz;
      if (pin) {
        prefix_cache_pinned_bytes_val += blob_sz;
      }
      prefix_snapshots.push_back(PrefixSnapshotEntry{
          .key = key,
          .tokens = sl.kv_tokens,
          .blob = std::move(blob),
          .pinned = pin,
          .last_use_seq = ++prefix_cache_clock,
      });
    } else if (nvme_tier != nullptr) {
      write_snapshot_to_nvme(key, sl.kv_tokens, std::move(blob));
    }
  }

  void suspend_slot_to_nvme(const SlotState &sl) {
    if (nvme_tier == nullptr || !sl.allocated || sl.cur_pos <= 0 ||
        sl.kv_tokens.size() != static_cast<std::size_t>(sl.cur_pos)) {
      return;
    }
    const std::uint64_t key = compute_snapshot_key(sl.kv_tokens);
    std::vector<std::byte> blob = serialize_slot_snapshot(sl);
    if (!blob.empty()) {
      write_snapshot_to_nvme(key, sl.kv_tokens, std::move(blob));
    }
  }

  std::size_t best_ram_snapshot_len(std::span<const std::int32_t> req_tokens,
                                    std::uint64_t *out_key = nullptr) const {
    std::size_t best_len = 0U;
    std::uint64_t best_key = 0ULL;
    for (const auto &e : prefix_snapshots) {
      if (!e.tokens.empty() && e.tokens.size() < req_tokens.size() &&
          e.tokens.size() > best_len &&
          std::equal(e.tokens.begin(), e.tokens.end(), req_tokens.begin())) {
        best_len = e.tokens.size();
        best_key = e.key;
      }
    }
    if (out_key != nullptr) *out_key = best_key;
    return best_len;
  }

  std::size_t best_nvme_snapshot_len(std::span<const std::int32_t> req_tokens,
                                     std::uint64_t *out_key = nullptr) const {
    std::size_t best_len = 0U;
    std::uint64_t best_key = 0ULL;
    for (const auto &rec : nvme_checkpoints) {
      if (!rec.tokens.empty() && rec.tokens.size() < req_tokens.size() &&
          rec.tokens.size() > best_len &&
          std::equal(rec.tokens.begin(), rec.tokens.end(), req_tokens.begin())) {
        best_len = rec.tokens.size();
        best_key = rec.session_key;
      }
    }
    if (out_key != nullptr) *out_key = best_key;
    return best_len;
  }

  bool restore_slot_from_ram_snapshot(SlotState &sl,
                                      std::span<const std::int32_t> req_tokens,
                                      std::uint64_t target_key) {
    std::vector<std::int32_t> snap_tokens;
    std::vector<std::byte> snap_blob;
    {
      std::scoped_lock lock(state_mu);
      auto it = std::find_if(
          prefix_snapshots.begin(), prefix_snapshots.end(),
          [target_key](const PrefixSnapshotEntry &e) {
            return e.key == target_key;
          });
      if (it == prefix_snapshots.end() || it->tokens.empty() ||
          it->tokens.size() >= req_tokens.size() ||
          !std::equal(it->tokens.begin(), it->tokens.end(), req_tokens.begin())) {
        return false;
      }
      it->last_use_seq = ++prefix_cache_clock;
      snap_tokens = it->tokens;
      snap_blob = it->blob;
    }
    return deserialize_slot_snapshot(sl, snap_blob, snap_tokens);
  }

  bool restore_slot_from_nvme(SlotState &sl,
                              std::span<const std::int32_t> req_tokens) {
    if (nvme_tier == nullptr || req_tokens.size() < 2U) {
      return false;
    }
    const NvmeSlotRecord *best = nullptr;
    for (const auto &rec : nvme_checkpoints) {
      if (!rec.tokens.empty() && rec.tokens.size() < req_tokens.size() &&
          std::equal(rec.tokens.begin(), rec.tokens.end(), req_tokens.begin())) {
        if (best == nullptr || rec.tokens.size() > best->tokens.size()) {
          best = &rec;
        }
      }
    }
    if (best == nullptr) {
      return false;
    }
    const auto loaded = nvme_tier->read_session(best->session_key,
                                                RopeScalingMode::off, 1.0);
    if (!loaded.has_value() || loaded->execution_identity != nvme_compat_id()) {
      return false;
    }
    const auto sp = loaded->kv_pages_span();
    if (!deserialize_slot_snapshot(sl, sp, best->tokens)) {
      return false;
    }
    nvme_restored_sessions.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
  }

  TrimCacheReport trim_cache_internal(std::uint64_t target_free_bytes) {
    (void)target_free_bytes;
    TrimCacheReport rep{};
    drain_and_clear_engram_prefetch();
    std::scoped_lock lock(state_mu);
    for (auto it = prefix_snapshots.begin(); it != prefix_snapshots.end();) {
      if (it->pinned) {
        ++it;
        continue;
      }
      const std::size_t sz = it->blob.size();
      if (nvme_tier != nullptr) {
        write_snapshot_to_nvme(it->key, it->tokens, std::move(it->blob));
      }
      prefix_cache_used_bytes_val =
          (prefix_cache_used_bytes_val >= sz)
              ? (prefix_cache_used_bytes_val - sz)
              : 0ULL;
      rep.freed_bytes += sz;
      ++rep.evicted_entries;
      it = prefix_snapshots.erase(it);
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
      auto &sl = slots[i];
      if (sl.active || !sl.allocated) continue;
      if (sl.cur_pos > 0 && nvme_tier != nullptr) {
        suspend_slot_to_nvme(sl);
      }
      if (i > 0U) {
        rep.freed_bytes += sl.allocated_bytes;
        ++rep.evicted_entries;
        sl.win_kv_cache.clear();
        sl.compress_kv_cache.clear();
        sl.index_k_cache.clear();
        sl.comp_kv_state.clear();
        sl.comp_sc_state.clear();
        sl.mtp_win_kv_cache.clear();
        sl.engram_token_cache.clear();
        sl.kv_tokens.clear();
        sl.prompt_and_gen_tokens.clear();
        sl.cur_pos = 0;
        sl.allocated_bytes = 0ULL;
        sl.allocated = false;
      } else {
        reset_slot(sl);
        ++rep.evicted_entries;
      }
    }
    rep.resident_bytes = main_weight_bytes + mtp_weight_bytes +
                         total_kv_bytes() + total_workspace_bytes() +
                         prefix_cache_used_bytes_val;
    return rep;
  }
};

// ---------------------------------------------------------------------------
// Stepped TaskImpl + Batch Execution
// ---------------------------------------------------------------------------

class DeepSeekV41Backend::TaskImpl final : public detail::BackendTask {
public:
  DeepSeekV41Backend::Impl &backend;
  SubmitRequest req;
  std::shared_ptr<std::atomic<bool>> cancelled;
  std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags;
  detail::EmitTokens emit_tokens;

  std::uint32_t slot_id = 0;
  bool prefilled = false;
  bool prefix_resolved = false;
  bool started_emitted = false;
  std::size_t prefill_offset = 0;
  std::uint32_t generated_count = 0;
  std::int32_t pending_input_token = 0;
  std::vector<float> pending_main_hidden;
  omlx::m5::detail::AdaptiveSpecController spec_ctrl;
  omlx::m5::detail::Dsv41ContextCopy ctx_copy;
  RequestStats rstats{};

  TaskImpl(DeepSeekV41Backend::Impl &b, SubmitRequest r,
           std::shared_ptr<std::atomic<bool>> c,
           std::shared_ptr<std::atomic<std::uint8_t>> cf, detail::EmitTokens e,
           std::uint32_t sid)
      : backend(b), req(std::move(r)), cancelled(std::move(c)),
        cancel_flags(std::move(cf)), emit_tokens(std::move(e)), slot_id(sid),
        spec_ctrl(b.make_dsv41_spec_controller()) {
    rstats.slot_id = static_cast<std::int32_t>(sid);
    rstats.decode_mode = "dsv41_mivt25e";
    resolve_prefix_now();
  }

  void resolve_prefix_now() {
    if (prefix_resolved) {
      return;
    }
    prefix_resolved = true;
    auto &sl = backend.slots[slot_id];
    backend.ensure_slot_allocated(sl);
    const std::span<const std::int32_t> prompt_span(req.prompt_tokens);

    std::size_t tier0_len = 0U;
    if (sl.cur_pos > 0 &&
        sl.kv_tokens.size() == static_cast<std::size_t>(sl.cur_pos) &&
        sl.kv_tokens.size() < prompt_span.size() &&
        std::equal(sl.kv_tokens.begin(), sl.kv_tokens.end(), prompt_span.begin())) {
      tier0_len = sl.kv_tokens.size();
    }

    std::uint64_t ram_key = 0ULL;
    std::size_t tier1_len = 0U;
    std::size_t tier2_len = 0U;
    {
      std::scoped_lock lock(backend.state_mu);
      tier1_len = backend.best_ram_snapshot_len(prompt_span, &ram_key);
      if (backend.nvme_tier != nullptr) {
        tier2_len = backend.best_nvme_snapshot_len(prompt_span);
      }
    }

    const std::size_t best_snap = std::max(tier1_len, tier2_len);
    if (tier0_len > 0U && tier0_len >= best_snap) {
      prefill_offset = tier0_len;
      rstats.prefix_restored_tokens = prefill_offset;
      backend.prefix_hits.fetch_add(1ULL, std::memory_order_relaxed);
      backend.prefix_restored_tokens.fetch_add(prefill_offset,
                                               std::memory_order_relaxed);
    } else if (best_snap > 0U) {
      if (sl.cur_pos > 0) {
        if (backend.nvme_tier != nullptr) {
          backend.suspend_slot_to_nvme(sl);
        }
        backend.store_snapshot_from_slot(sl, /*pin=*/false);
      }
      bool restored = false;
      if (tier1_len >= tier2_len && tier1_len > 0U) {
        restored = backend.restore_slot_from_ram_snapshot(sl, prompt_span, ram_key);
      }
      if (!restored && tier2_len > 0U && backend.nvme_tier != nullptr) {
        restored = backend.restore_slot_from_nvme(sl, prompt_span);
      }
      if (restored) {
        prefill_offset = static_cast<std::size_t>(sl.cur_pos);
        rstats.prefix_restored_tokens = prefill_offset;
        backend.prefix_hits.fetch_add(1ULL, std::memory_order_relaxed);
        backend.prefix_restored_tokens.fetch_add(prefill_offset,
                                                 std::memory_order_relaxed);
      } else {
        backend.reset_slot(sl);
        backend.prefix_misses.fetch_add(1ULL, std::memory_order_relaxed);
      }
    } else {
      if (sl.cur_pos > 0) {
        if (backend.nvme_tier != nullptr) {
          backend.suspend_slot_to_nvme(sl);
        }
        backend.store_snapshot_from_slot(sl, /*pin=*/false);
      }
      backend.reset_slot(sl);
      backend.prefix_misses.fetch_add(1ULL, std::memory_order_relaxed);
    }
    sl.prompt_and_gen_tokens.assign(req.prompt_tokens.begin(),
                                    req.prompt_tokens.end());
    if (req.prefill_progress != nullptr) {
      req.prefill_progress->total_tokens.store(
          static_cast<std::uint32_t>(req.prompt_tokens.size()),
          std::memory_order_relaxed);
      req.prefill_progress->cached_tokens.store(
          static_cast<std::uint32_t>(prefill_offset),
          std::memory_order_relaxed);
      req.prefill_progress->processed_tokens.store(
          static_cast<std::uint32_t>(prefill_offset),
          std::memory_order_relaxed);
      req.prefill_progress->phase.store(1U, std::memory_order_release);
    }
  }

  ~TaskImpl() override {
    if (req.prefill_progress != nullptr) {
      req.prefill_progress->phase.store(3U, std::memory_order_release);
    }
    std::scoped_lock lock(backend.state_mu);
    if (slot_id < backend.slots.size()) {
      backend.slots[slot_id].active = false;
      backend.slots[slot_id].last_used_seq = ++backend.slot_use_clock;
    }
    if (backend.active_requests.load(std::memory_order_relaxed) > 0ULL) {
      backend.active_requests.fetch_sub(1ULL, std::memory_order_relaxed);
    }
  }

  [[nodiscard]] std::optional<RequestStats> consume_started_event() override {
    if (started_emitted) return std::nullopt;
    started_emitted = true;
    return rstats;
  }

  [[nodiscard]] std::optional<RequestStats> request_stats() const override {
    return rstats;
  }

  [[nodiscard]] bool check_stop_seq(const std::vector<std::int32_t> &gen) const {
    for (const auto &seq : req.stop_token_seqs) {
      if (gen.size() >= seq.size() &&
          std::equal(seq.begin(), seq.end(),
                     gen.end() - static_cast<std::ptrdiff_t>(seq.size()))) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] std::optional<detail::ExecutionResult> advance() override {
    if (cancelled && cancelled->load(std::memory_order_acquire)) {
      return detail::ExecutionResult{
          .kind = EventKind::aborted,
          .finish_reason = "cancelled",
          .request_stats = rstats,
      };
    }

    auto &sl = backend.slots[slot_id];

    if (!prefilled) {
      if (!prefix_resolved) {
        resolve_prefix_now();
      }

      std::uint32_t active_slots = 1U;
      std::uint32_t total_active_tokens = static_cast<std::uint32_t>(req.prompt_tokens.size());
      {
        std::scoped_lock lock(backend.state_mu);
        std::uint32_t cnt = 0U;
        std::uint32_t toks_sum = 0U;
        for (std::size_t i = 0; i < backend.slots.size(); ++i) {
          if (backend.slots[i].active) {
            ++cnt;
            toks_sum += static_cast<std::uint32_t>(backend.slots[i].cur_pos);
          }
        }
        active_slots = std::max(1U, cnt);
        total_active_tokens = std::max(total_active_tokens, toks_sum);
      }
      const std::uint32_t chunk_sz = DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(
          backend.prefill_chunk_base, active_slots, total_active_tokens);
      const std::size_t rem = req.prompt_tokens.size() - prefill_offset;
      std::size_t ced_span_end = req.prompt_tokens.size();
      std::size_t pin_target_end = 0U;
      for (const auto &tgt : req.checkpoint_targets) {
        if ((tgt.pin || tgt.kind == PrefixCheckpointKind::SharedPinned) &&
            tgt.token_offset >= 256U &&
            tgt.token_offset > prefill_offset &&
            static_cast<std::size_t>(tgt.token_offset) + 16U < req.prompt_tokens.size()) {
          const std::span<const std::int32_t> pin_span(
              req.prompt_tokens.data(), tgt.token_offset);
          bool already_cached = false;
          {
            std::scoped_lock lock(backend.state_mu);
            already_cached = backend.has_exact_prefix_snapshot(pin_span);
          }
          if (!already_cached) {
            ced_span_end = static_cast<std::size_t>(tgt.token_offset);
            pin_target_end = ced_span_end;
            break;
          }
        }
      }
      const auto ced = backend.plan_ced_chunk(
          prefill_offset, ced_span_end, chunk_sz, /*allow_ced=*/true);
      const std::uint32_t cur_len = ced.cur_len;
      const bool pin_after_chunk =
          (pin_target_end > 0U && prefill_offset + cur_len == pin_target_end);
      const bool serialize_heavy =
          DeepSeekV41RuntimePolicy::requires_heavy_prefill_serialization(
              active_slots, static_cast<std::uint32_t>(rem));
      std::unique_lock<std::mutex> heavy_lock(backend.heavy_prefill_mu,
                                              std::defer_lock);
      if (serialize_heavy) {
        heavy_lock.lock();
      }

      std::array<SlotState *, 1> sptr = {&sl};
      std::array<std::int32_t, 1> spos = {sl.cur_pos};
      const std::span<const std::int32_t> chunk_span(
          req.prompt_tokens.data() + prefill_offset, cur_len);
      const bool is_last_chunk = (prefill_offset + cur_len == req.prompt_tokens.size());
      std::span<const std::int32_t> next_chunk_span{};
      std::int32_t next_chunk_pos = -1;
      if (active_slots == 1U && !is_last_chunk) {
        const std::size_t next_off = prefill_offset + cur_len;
        const std::size_t next_span_end =
            (pin_target_end > 0U && next_off < pin_target_end)
                ? pin_target_end
                : req.prompt_tokens.size();
        const auto next_ced = backend.plan_ced_chunk(
            next_off, next_span_end, chunk_sz, /*allow_ced=*/true);
        if (next_ced.cur_len > 0U) {
          next_chunk_span = std::span<const std::int32_t>(
              req.prompt_tokens.data() + next_off, next_ced.cur_len);
          next_chunk_pos = sl.cur_pos + static_cast<std::int32_t>(cur_len);
        }
      }
      const bool need_mh =
          !ced.encoder_only && backend.mtp_enabled_cfg &&
          (prefill_offset + cur_len +
               static_cast<std::size_t>(backend.cfg.sliding_window) >
           req.prompt_tokens.size());
      const bool use_gpu_argmax =
          is_last_chunk && (req.sampling.temperature <= 0.0F) && !req.sampling.has_penalties();
      const bool skip_cpu_logits =
          is_last_chunk && !req.sampling.has_penalties();
      const auto out = backend.run_backbone_step(
          sptr, chunk_span, spos, cur_len, false, need_mh, {}, use_gpu_argmax,
          skip_cpu_logits, next_chunk_span, next_chunk_pos, ced.encoder_only);
      sl.cur_pos += static_cast<std::int32_t>(cur_len);
      sl.kv_tokens.insert(sl.kv_tokens.end(), chunk_span.begin(), chunk_span.end());
      prefill_offset += cur_len;
      rstats.prefill_computed_tokens += cur_len;
      if (req.prefill_progress != nullptr) {
        req.prefill_progress->processed_tokens.store(
            static_cast<std::uint32_t>(prefill_offset),
            std::memory_order_relaxed);
      }
      if (pin_after_chunk && !is_last_chunk) {
        backend.store_snapshot_from_slot(sl, /*pin=*/true);
      }

      if (!is_last_chunk) {
        return std::nullopt;
      }
      // Save clean pre-generation prompt snapshot before decode mutates slot.
      backend.store_snapshot_from_slot(sl, /*pin=*/false);
      if (req.prefill_progress != nullptr) {
        req.prefill_progress->phase.store(2U, std::memory_order_release);
      }
      prefilled = true;
      std::int32_t tok = 0;
      if (use_gpu_argmax) {
        tok = out.argmax_tokens[0];
      } else if (!req.sampling.has_penalties()) {
        const std::uint64_t pos_p = static_cast<std::uint64_t>(sl.cur_pos);
        tok = backend.sample_from_gpu_bf16_logits(
            1U, req.sampling, std::span<const std::uint64_t>(&pos_p, 1U))[0];
      } else {
        tok = backend.sample_row(out.logits, req.sampling,
                                 static_cast<std::uint64_t>(sl.cur_pos),
                                 sl.prompt_and_gen_tokens);
      }
      sl.prompt_and_gen_tokens.push_back(tok);
      pending_input_token = tok;
      if (!backend.disable_context_copy) {
        ctx_copy.reset();
        ctx_copy.init_or_sync(sl.prompt_and_gen_tokens);
      }
      if (need_mh && !out.main_hidden.empty()) {
        const std::size_t row_mh =
            backend.cfg.dspark_target_layer_ids.size() *
            static_cast<std::size_t>(backend.cfg.hidden_size);
        pending_main_hidden.assign(
            out.main_hidden.end() - static_cast<std::ptrdiff_t>(row_mh),
            out.main_hidden.end());
      }
      generated_count = 1U;
      backend.total_tokens_emitted.fetch_add(1ULL, std::memory_order_relaxed);
      if (emit_tokens.fn) {
        emit_tokens.fn({tok}, {});
      }
      if (generated_count >= static_cast<std::uint32_t>(req.max_new_tokens) ||
          check_stop_seq(sl.prompt_and_gen_tokens)) {
        return detail::ExecutionResult{
            .kind = EventKind::finished,
            .finish_reason =
                (generated_count >= static_cast<std::uint32_t>(req.max_new_tokens))
                    ? "length"
                    : "stop",
            .request_stats = rstats,
        };
      }
      return std::nullopt;
    }

    // DSpark 3L MTP speculative decode step (when enabled, primed, and >=2 tokens remain)
    const std::uint32_t remaining_budget =
        (generated_count < static_cast<std::uint32_t>(req.max_new_tokens))
            ? (static_cast<std::uint32_t>(req.max_new_tokens) - generated_count)
            : 0U;
    if (backend.mtp_enabled_cfg && !pending_main_hidden.empty() &&
        !req.sampling.has_penalties() && remaining_budget >= 2U) {
      if (sl.cur_pos >= static_cast<std::int32_t>(backend.max_context)) {
        return detail::ExecutionResult{
            .kind = EventKind::finished,
            .finish_reason = "length",
            .request_stats = rstats,
        };
      }
      const std::uint32_t ctx_room =
          backend.max_context - static_cast<std::uint32_t>(sl.cur_pos);
      const std::uint32_t ctx_k_cap = (ctx_room > 1U) ? (ctx_room - 1U) : 0U;
      const std::uint32_t blk_k =
          static_cast<std::uint32_t>(std::max(1, backend.cfg.dspark_block_size));
      const std::uint32_t max_spec_k =
          std::min<std::uint32_t>({blk_k, remaining_budget - 1U, ctx_k_cap});
      const std::uint32_t max_wide_k = std::min<std::uint32_t>(
          {omlx::m5::detail::Dsv41ContextCopy::kWideCopy, remaining_budget - 1U,
           ctx_k_cap});
      std::vector<std::int32_t> drafted;
      std::vector<float> draft_conf;
      bool used_context_copy = false;
      double draft_ms_round = 0.0;
      if (!backend.disable_context_copy && max_spec_k >= 2U) {
        ctx_copy.init_or_sync(sl.prompt_and_gen_tokens);
        auto prop = ctx_copy.propose(max_spec_k, max_wide_k);
        if (spec_ctrl.allow_dsv41_context_copy(
                0U, static_cast<std::uint32_t>(prop.tokens.size()),
                prop.match_len, max_spec_k)) {
          drafted = std::move(prop.tokens);
          used_context_copy = true;
        }
      }
      if (!used_context_copy && max_spec_k >= 1U) {
        std::uint32_t draft_k = max_spec_k;
        const bool use_conf_cut =
            !backend.disable_confidence_cut && !backend.disable_dynamic_k;
        if (!use_conf_cut && !backend.disable_dynamic_k && blk_k >= 3U) {
          omlx::m5::detail::SpecSlotQuery sq{};
          sq.slot = 0U;
          sq.max_k = max_spec_k;
          sq.context_tokens = static_cast<std::uint32_t>(std::max(0, sl.cur_pos));
          sq.temperature = req.sampling.temperature;
          draft_k = spec_ctrl.select_single_depth(sq).k;
          if (draft_k == 0U) draft_k = 1U;
        }
        const auto td_r0 = std::chrono::steady_clock::now();
        drafted = backend.run_dspark_draft(
            sl, pending_input_token, pending_main_hidden, sl.cur_pos - 1,
            req.sampling, draft_k, use_conf_cut ? &draft_conf : nullptr);
        const auto td_r1 = std::chrono::steady_clock::now();
        draft_ms_round =
            std::chrono::duration<double, std::milli>(td_r1 - td_r0).count();
        if (use_conf_cut && drafted.size() > 1U) {
          const std::uint32_t cut_k = spec_ctrl.choose_dsv41_confidence_depth(
              0U, draft_conf, static_cast<std::uint32_t>(drafted.size()));
          drafted.resize(cut_k);
        }
      }
      if (backend.profile_enabled) {
        backend.prof.mtp_k_hist[std::min<std::size_t>(drafted.size(), 7U)] += 1U;
        if (used_context_copy) {
          ++backend.prof.cc_rounds;
          backend.prof.cc_proposed += drafted.size();
        }
      }
      std::vector<std::int32_t> verify_in;
      verify_in.reserve(1U + drafted.size());
      verify_in.push_back(pending_input_token);
      for (std::int32_t dt : drafted) verify_in.push_back(dt);
      const std::uint32_t vlen = static_cast<std::uint32_t>(verify_in.size());
      std::vector<std::uint32_t> row_idxs(vlen);
      std::iota(row_idxs.begin(), row_idxs.end(), 0U);

      const std::uint32_t sp = static_cast<std::uint32_t>(sl.cur_pos);
      backend.gpu_save_verify_state(sl, sp, vlen);
      std::array<SlotState *, 1> sptr = {&sl};
      std::array<std::int32_t, 1> spos = {sl.cur_pos};
      const bool greedy = (req.sampling.temperature <= 0.0F);
      const auto tv_r0 = std::chrono::steady_clock::now();
      const auto vout = backend.run_backbone_step(
          sptr, verify_in, spos, vlen, false, true, row_idxs, greedy,
          /*skip_cpu_logits_copy=*/true);
      const auto tv_r1 = std::chrono::steady_clock::now();
      const double verify_ms_round =
          std::chrono::duration<double, std::milli>(tv_r1 - tv_r0).count();

      std::vector<std::int32_t> target_toks(vlen);
      if (greedy) {
        target_toks = vout.argmax_tokens;
      } else {
        std::vector<std::uint64_t> positions(vlen);
        for (std::uint32_t k = 0; k < vlen; ++k) {
          positions[k] = static_cast<std::uint64_t>(sl.cur_pos + static_cast<std::int32_t>(k) + 1);
        }
        target_toks = backend.sample_from_gpu_bf16_logits(vlen, req.sampling, positions);
      }

      std::vector<std::int32_t> newly_emitted;
      std::uint32_t accepted = 0U;
      std::int32_t bonus_tok = 0;
      bool stop_hit = false;
      std::string stop_reason = "length";

      for (std::uint32_t k = 0; k < vlen; ++k) {
        const std::int32_t target_tok = target_toks[k];
        newly_emitted.push_back(target_tok);
        sl.prompt_and_gen_tokens.push_back(target_tok);
        ++generated_count;
        const bool reached_max =
            (generated_count >= static_cast<std::uint32_t>(req.max_new_tokens));
        const bool matched_stop = check_stop_seq(sl.prompt_and_gen_tokens);
        if (k < drafted.size() && target_tok == drafted[k] &&
            !reached_max && !matched_stop) {
          ++accepted;
        } else {
          bonus_tok = target_tok;
          if (reached_max || matched_stop) {
            stop_hit = true;
            stop_reason = reached_max ? "length" : "stop";
          }
          break;
        }
      }

      if (accepted < drafted.size()) {
        backend.gpu_restore_verify_state(sl, sp, accepted, vlen);
      }
      const std::uint32_t advance_pos = accepted + 1U;
      sl.cur_pos += static_cast<std::int32_t>(advance_pos);
      sl.mtp_kv_seeded_pos = std::min(sl.mtp_kv_seeded_pos, sl.cur_pos - 1);
      if (!backend.disable_context_copy) {
        ctx_copy.append_committed(newly_emitted);
        if (used_context_copy) {
          ctx_copy.observe(accepted, static_cast<std::uint32_t>(drafted.size()));
          if (backend.profile_enabled) {
            backend.prof.cc_accepted += accepted;
          }
        }
      }
      if (!drafted.empty()) {
        if (!backend.disable_confidence_cut && !backend.disable_dynamic_k) {
          spec_ctrl.observe_dsv41_hybrid_round(
              0U, used_context_copy, static_cast<std::uint32_t>(drafted.size()),
              accepted, blk_k, draft_ms_round, verify_ms_round, draft_conf);
        } else if (!backend.disable_dynamic_k && !used_context_copy) {
          const bool unclipped =
              (generated_count < static_cast<std::uint32_t>(req.max_new_tokens)) &&
              !stop_hit;
          spec_ctrl.observe_round(
              0U, static_cast<std::uint32_t>(drafted.size()), accepted, unclipped,
              draft_ms_round, verify_ms_round, 0.45, vlen, false, 1U);
        }
      }
      for (std::uint32_t i = 0; i < advance_pos; ++i) {
        sl.kv_tokens.push_back(verify_in[i]);
      }
      pending_input_token = bonus_tok;
      const std::size_t row_mh =
          backend.cfg.dspark_target_layer_ids.size() *
          static_cast<std::size_t>(backend.cfg.hidden_size);
      if (!vout.main_hidden.empty()) {
        pending_main_hidden.assign(
            vout.main_hidden.begin() +
                static_cast<std::ptrdiff_t>(accepted * row_mh),
            vout.main_hidden.begin() +
                static_cast<std::ptrdiff_t>((accepted + 1U) * row_mh));
      }

      ++rstats.spec_rounds;
      rstats.draft_proposed += drafted.size();
      rstats.draft_accepted += accepted;
      rstats.draft_committed += newly_emitted.size();
      backend.spec_rounds_total.fetch_add(1ULL, std::memory_order_relaxed);
      backend.spec_proposal_tokens_total.fetch_add(drafted.size(),
                                                  std::memory_order_relaxed);
      backend.spec_accepted_tokens_total.fetch_add(accepted,
                                                  std::memory_order_relaxed);
      backend.total_tokens_emitted.fetch_add(newly_emitted.size(),
                                             std::memory_order_relaxed);
      if (emit_tokens.fn && !newly_emitted.empty()) {
        emit_tokens.fn(newly_emitted, {});
      }
      if (stop_hit ||
          (cancel_flags &&
           (cancel_flags->load(std::memory_order_acquire) & 3U) != 0U)) {
        return detail::ExecutionResult{
            .kind = EventKind::finished,
            .finish_reason = stop_hit ? stop_reason : "stop",
            .request_stats = rstats,
        };
      }
      return std::nullopt;
    }

    // Pure AR decode single step (GPU argmax when greedy & penalty-free, else GPU PositionKeyedSampler)
    std::array<SlotState *, 1> sptr = {&sl};
    std::array<std::int32_t, 1> spos = {sl.cur_pos};
    std::array<std::int32_t, 1> in_tok = {pending_input_token};
    const bool use_gpu_argmax =
        (req.sampling.temperature <= 0.0F) && !req.sampling.has_penalties();
    const bool skip_cpu_logits = !req.sampling.has_penalties();
    const bool reprime_mh =
        backend.mtp_enabled_cfg && !req.sampling.has_penalties() &&
        (generated_count + 2U <= static_cast<std::uint32_t>(req.max_new_tokens));
    const auto out = backend.run_backbone_step(
        sptr, in_tok, spos, 1U, false, reprime_mh, {}, use_gpu_argmax, skip_cpu_logits);
    sl.cur_pos += 1;
    sl.kv_tokens.push_back(pending_input_token);
    ++rstats.ar_steps;
    std::int32_t tok = 0;
    if (use_gpu_argmax) {
      tok = out.argmax_tokens[0];
    } else if (!req.sampling.has_penalties()) {
      const std::uint64_t pos_p = static_cast<std::uint64_t>(sl.cur_pos);
      tok = backend.sample_from_gpu_bf16_logits(
          1U, req.sampling, std::span<const std::uint64_t>(&pos_p, 1U))[0];
    } else {
      tok = backend.sample_row(out.logits, req.sampling,
                               static_cast<std::uint64_t>(sl.cur_pos),
                               sl.prompt_and_gen_tokens);
    }
    sl.prompt_and_gen_tokens.push_back(tok);
    pending_input_token = tok;
    if (reprime_mh && !out.main_hidden.empty()) {
      const std::size_t row_mh =
          backend.cfg.dspark_target_layer_ids.size() *
          static_cast<std::size_t>(backend.cfg.hidden_size);
      pending_main_hidden.assign(
          out.main_hidden.end() - static_cast<std::ptrdiff_t>(row_mh),
          out.main_hidden.end());
    } else {
      pending_main_hidden.clear();
    }
    ++generated_count;
    backend.total_tokens_emitted.fetch_add(1ULL, std::memory_order_relaxed);
    if (emit_tokens.fn) {
      emit_tokens.fn({tok}, {});
    }
    if (generated_count >= static_cast<std::uint32_t>(req.max_new_tokens) ||
        (cancel_flags &&
         (cancel_flags->load(std::memory_order_acquire) & 3U) != 0U) ||
        check_stop_seq(sl.prompt_and_gen_tokens)) {
      return detail::ExecutionResult{
          .kind = EventKind::finished,
          .finish_reason =
              (generated_count >= static_cast<std::uint32_t>(req.max_new_tokens))
                  ? "length"
                  : "stop",
          .request_stats = rstats,
      };
    }
    return std::nullopt;
  }
};

// ---------------------------------------------------------------------------
// DeepSeekV41Backend public API
// ---------------------------------------------------------------------------

DeepSeekV41Backend::DeepSeekV41Backend(const LoadOptions &options)
    : impl_(std::make_unique<Impl>(options)) {}

DeepSeekV41Backend::~DeepSeekV41Backend() = default;

void DeepSeekV41Backend::bind_owner(std::thread::id owner) {
  impl_->owner_thread = owner;
  impl_->owner_bound = true;
}

detail::ExecutionResult DeepSeekV41Backend::execute(
    std::uint64_t /*request_id*/, const SubmitRequest &request,
    const std::atomic<bool> &cancelled, const detail::EmitTokens &emit_tokens) {
  auto c_ptr = std::make_shared<std::atomic<bool>>(
      cancelled.load(std::memory_order_acquire));
  auto task = start(request, c_ptr, nullptr, emit_tokens);
  for (;;) {
    c_ptr->store(cancelled.load(std::memory_order_acquire),
                 std::memory_order_release);
    if (auto res = task->advance()) {
      return *res;
    }
  }
}

std::unique_ptr<detail::BackendTask> DeepSeekV41Backend::start(
    SubmitRequest request, std::shared_ptr<std::atomic<bool>> cancelled,
    detail::EmitTokens emit_tokens) {
  return start(std::move(request), std::move(cancelled), nullptr,
               std::move(emit_tokens));
}

std::unique_ptr<detail::BackendTask> DeepSeekV41Backend::start(
    SubmitRequest request, std::shared_ptr<std::atomic<bool>> cancelled,
    std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags,
    detail::EmitTokens emit_tokens) {
  if (request.vision_input != nullptr &&
      (!request.vision_input->images.empty() ||
       !request.vision_input->spans.empty())) {
    throw std::invalid_argument(
        "DeepSeek-V4.1-Flash vision encoder is not mounted; multimodal image inputs are unsupported");
  }
  std::uint32_t sid = 0U;
  {
    std::scoped_lock lock(impl_->state_mu);
    std::optional<std::uint32_t> best_prefix_sid;
    std::size_t best_prefix_len = 0U;
    std::optional<std::uint32_t> lru_idle_sid;
    std::uint64_t lru_seq = std::numeric_limits<std::uint64_t>::max();
    for (std::uint32_t i = 0; i < impl_->slots.size(); ++i) {
      const auto &sl = impl_->slots[i];
      if (sl.active) continue;
      if (sl.last_used_seq < lru_seq) {
        lru_seq = sl.last_used_seq;
        lru_idle_sid = i;
      }
      if (sl.cur_pos > 0 &&
          sl.kv_tokens.size() == static_cast<std::size_t>(sl.cur_pos) &&
          sl.kv_tokens.size() < request.prompt_tokens.size() &&
          sl.kv_tokens.size() > best_prefix_len &&
          std::equal(sl.kv_tokens.begin(), sl.kv_tokens.end(),
                     request.prompt_tokens.begin())) {
        best_prefix_len = sl.kv_tokens.size();
        best_prefix_sid = i;
      }
    }
    if (!lru_idle_sid.has_value()) {
      throw std::runtime_error("All DeepSeek-V4.1 concurrency slots occupied");
    }
    sid = best_prefix_sid.value_or(*lru_idle_sid);
    impl_->slots[sid].active = true;
  }
  impl_->active_requests.fetch_add(1ULL, std::memory_order_relaxed);
  return std::make_unique<TaskImpl>(*impl_, std::move(request),
                                    std::move(cancelled),
                                    std::move(cancel_flags),
                                    std::move(emit_tokens), sid);
}

bool DeepSeekV41Backend::cancel(std::uint64_t /*request_id*/) { return true; }

bool DeepSeekV41Backend::stop_generation(std::uint64_t /*request_id*/) {
  return true;
}

detail::WaitingPrefixMatch DeepSeekV41Backend::acquire_waiting_prefix_lease(
    std::span<const std::int32_t> prompt_tokens) {
  detail::WaitingPrefixMatch m{};
  if (prompt_tokens.size() < 2U) {
    return m;
  }
  std::scoped_lock lock(impl_->state_mu);
  std::size_t best = 0U;
  for (const auto &sl : impl_->slots) {
    if (sl.active || sl.cur_pos <= 0 ||
        sl.kv_tokens.size() != static_cast<std::size_t>(sl.cur_pos) ||
        sl.kv_tokens.size() >= prompt_tokens.size()) {
      continue;
    }
    if (sl.kv_tokens.size() > best &&
        std::equal(sl.kv_tokens.begin(), sl.kv_tokens.end(),
                   prompt_tokens.begin())) {
      best = sl.kv_tokens.size();
    }
  }
  best = std::max(best, impl_->best_ram_snapshot_len(prompt_tokens));
  if (impl_->nvme_tier != nullptr) {
    best = std::max(best, impl_->best_nvme_snapshot_len(prompt_tokens));
  }
  m.matched_tokens = static_cast<std::uint32_t>(best);
  return m;
}

bool DeepSeekV41Backend::batch_enabled() const {
  return impl_->slot_batch_mode && impl_->max_concurrency >= 2U;
}

std::vector<std::optional<detail::ExecutionResult>>
DeepSeekV41Backend::advance_batch(
    std::span<detail::BackendTask *const> tasks,
    const std::function<bool()> & /*warm_admission_pending*/) {
  std::vector<std::optional<detail::ExecutionResult>> results(tasks.size());
  std::vector<std::size_t> dec_idx;
  std::vector<SlotState *> dec_slots;
  std::vector<std::int32_t> dec_tokens;
  std::vector<std::int32_t> dec_pos;

  for (std::size_t i = 0; i < tasks.size(); ++i) {
    auto *t = dynamic_cast<TaskImpl *>(tasks[i]);
    if (t == nullptr) {
      results[i] = tasks[i]->advance();
      continue;
    }
    if (!t->prefilled ||
        (t->cancelled && t->cancelled->load(std::memory_order_acquire))) {
      results[i] = t->advance();
      continue;
    }
    dec_idx.push_back(i);
    auto &sl = impl_->slots[t->slot_id];
    dec_slots.push_back(&sl);
    dec_tokens.push_back(t->pending_input_token);
    dec_pos.push_back(sl.cur_pos);
  }

  if (dec_slots.size() <= 1U) {
    for (std::size_t idx : dec_idx) {
      results[idx] = tasks[idx]->advance();
    }
    return results;
  }

  bool all_greedy_no_pen = true;
  bool all_no_penalties = true;
  const std::uint32_t B_u = static_cast<std::uint32_t>(dec_idx.size());
  const std::uint32_t blk_k =
      static_cast<std::uint32_t>(std::max(1, impl_->cfg.dspark_block_size));
  const std::uint32_t b_k_cap =
      (B_u == 2U) ? impl_->batch_mtp_k_b2
                  : ((B_u == 3U) ? 1U
                                 : ((B_u == 4U) ? impl_->batch_mtp_k_b4 : 0U));
  const std::uint32_t safe_k_cap =
      (B_u > 0U && 8U / B_u >= 2U)
          ? std::min<std::uint32_t>({b_k_cap, blk_k, (8U / B_u) - 1U})
          : 0U;
  bool can_batch_mtp =
      impl_->mtp_enabled_cfg && !impl_->disable_batch_mtp &&
      B_u >= 2U && B_u <= impl_->batch_mtp_max_b && safe_k_cap >= 1U &&
      !impl_->row_exact_mode;
  for (std::size_t idx : dec_idx) {
    auto *t = static_cast<TaskImpl *>(tasks[idx]);
    const auto &sl = impl_->slots[t->slot_id];
    if (t->req.sampling.has_penalties()) {
      all_greedy_no_pen = false;
      all_no_penalties = false;
      can_batch_mtp = false;
      break;
    }
    if (t->req.sampling.temperature > 0.0F) {
      all_greedy_no_pen = false;
    }
    const std::uint32_t rem =
        (t->generated_count < static_cast<std::uint32_t>(t->req.max_new_tokens))
            ? (static_cast<std::uint32_t>(t->req.max_new_tokens) - t->generated_count)
            : 0U;
    if (t->pending_main_hidden.empty() || rem < 2U || sl.cur_pos < 1 ||
        static_cast<std::uint64_t>(sl.cur_pos) + 2ULL > impl_->max_context) {
      can_batch_mtp = false;
    }
  }

  if (can_batch_mtp) {
    const std::size_t B = dec_idx.size();
    std::vector<std::uint32_t> max_k_slot(B, 0U);
    std::vector<std::vector<std::int32_t>> drafted(B);
    std::vector<std::vector<float>> draft_confs(B);
    std::vector<std::uint8_t> used_cc(B, 0U);
    std::vector<std::size_t> dspark_idx;
    std::vector<SlotState *> d_slots;
    std::vector<std::int32_t> d_seeds;
    std::vector<std::span<const float>> d_mh;
    std::vector<std::int32_t> d_sps;
    std::vector<SamplingSpec> d_samp;
    std::uint32_t max_d_k = 0U;
    std::uint32_t min_ctx_k = safe_k_cap;
    const bool use_conf_cut =
        !impl_->disable_confidence_cut && !impl_->disable_dynamic_k;

    for (std::size_t j = 0; j < B; ++j) {
      auto *t = static_cast<TaskImpl *>(tasks[dec_idx[j]]);
      auto *sl = dec_slots[j];
      const std::uint32_t rem =
          static_cast<std::uint32_t>(t->req.max_new_tokens) - t->generated_count;
      const std::uint32_t ctx_room =
          impl_->max_context - static_cast<std::uint32_t>(sl->cur_pos);
      const std::uint32_t ctx_k = (ctx_room > 1U) ? (ctx_room - 1U) : 0U;
      min_ctx_k = std::min(min_ctx_k, ctx_k);
      max_k_slot[j] = std::min<std::uint32_t>({safe_k_cap, rem - 1U, ctx_k});

      if (!impl_->disable_context_copy && max_k_slot[j] >= 2U) {
        t->ctx_copy.init_or_sync(sl->prompt_and_gen_tokens);
        auto prop = t->ctx_copy.propose(max_k_slot[j], max_k_slot[j]);
        if (t->spec_ctrl.allow_dsv41_context_copy(
                0U, static_cast<std::uint32_t>(prop.tokens.size()),
                prop.match_len, max_k_slot[j])) {
          drafted[j] = std::move(prop.tokens);
          if (drafted[j].size() > max_k_slot[j]) drafted[j].resize(max_k_slot[j]);
          used_cc[j] = 1U;
        }
      }
      if (!used_cc[j] && max_k_slot[j] >= 1U) {
        dspark_idx.push_back(j);
        d_slots.push_back(sl);
        d_seeds.push_back(t->pending_input_token);
        d_mh.push_back(t->pending_main_hidden);
        d_sps.push_back(sl->cur_pos - 1);
        d_samp.push_back(t->req.sampling);
        max_d_k = std::max(max_d_k, max_k_slot[j]);
      }
    }
    if (!dspark_idx.empty()) {
      std::vector<std::vector<float>> confs;
      auto d_out = impl_->run_dspark_draft_batch(
          d_slots, d_seeds, d_mh, d_sps, d_samp, max_d_k,
          use_conf_cut ? &confs : nullptr);
      for (std::size_t a = 0; a < dspark_idx.size(); ++a) {
        const std::size_t j = dspark_idx[a];
        auto *t = static_cast<TaskImpl *>(tasks[dec_idx[j]]);
        drafted[j] = std::move(d_out[a]);
        if (drafted[j].size() > max_k_slot[j]) drafted[j].resize(max_k_slot[j]);
        if (use_conf_cut) {
          draft_confs[j] = std::move(confs[a]);
          if (draft_confs[j].size() > drafted[j].size())
            draft_confs[j].resize(drafted[j].size());
          if (drafted[j].size() > 1U) {
            const std::uint32_t cut_k = t->spec_ctrl.choose_dsv41_confidence_depth(
                0U, draft_confs[j], static_cast<std::uint32_t>(drafted[j].size()));
            drafted[j].resize(std::min<std::uint32_t>(cut_k, max_k_slot[j]));
          }
        }
      }
    }

    std::uint32_t k_common = 0U;
    for (std::size_t j = 0; j < B; ++j) {
      k_common = std::max(k_common, static_cast<std::uint32_t>(drafted[j].size()));
    }
    k_common = std::min(k_common, min_ctx_k);
    if (k_common >= 1U) {
      const std::uint32_t vlen = k_common + 1U;
      std::vector<std::uint32_t> valid_drafts(B, 0U);
      std::vector<std::uint32_t> sps(B, 0U);
      std::vector<std::int32_t> verify_in(B * vlen, 0);
      std::vector<std::uint32_t> all_row_idxs(B * vlen);
      for (std::size_t j = 0; j < B; ++j) {
        if (drafted[j].size() > k_common) drafted[j].resize(k_common);
        valid_drafts[j] = static_cast<std::uint32_t>(drafted[j].size());
        sps[j] = static_cast<std::uint32_t>(dec_pos[j]);
        verify_in[j * vlen + 0U] = dec_tokens[j];
        for (std::uint32_t k = 0; k < k_common; ++k) {
          verify_in[j * vlen + 1U + k] =
              (k < valid_drafts[j]) ? drafted[j][k] : dec_tokens[j];
        }
        for (std::uint32_t k = 0; k < vlen; ++k) {
          all_row_idxs[j * vlen + k] = static_cast<std::uint32_t>(j * vlen + k);
        }
      }

      impl_->gpu_save_verify_state_batch(dec_slots, sps, vlen);
      const auto vout = impl_->run_backbone_step(
          dec_slots, verify_in, dec_pos, vlen, false, true, all_row_idxs,
          all_greedy_no_pen, /*skip_cpu_logits_copy=*/true);

      std::vector<std::int32_t> target_toks(B * vlen, 0);
      if (all_greedy_no_pen) {
        target_toks = vout.argmax_tokens;
      } else {
        std::vector<PositionSamplingRow> prows(B * vlen);
        for (std::size_t j = 0; j < B; ++j) {
          auto *t = static_cast<TaskImpl *>(tasks[dec_idx[j]]);
          const auto &sp = t->req.sampling;
          for (std::uint32_t k = 0; k < vlen; ++k) {
            PositionSamplingRow row{};
            row.seed = sp.seed;
            row.position = static_cast<std::uint64_t>(dec_pos[j]) + k + 1ULL;
            row.purpose = target_sampling_purpose;
            row.temperature = sp.temperature;
            row.top_p = sp.top_p;
            row.min_p = sp.min_p;
            row.top_k = static_cast<std::uint32_t>(std::max(0, sp.top_k));
            row.valid = 1U;
            prows[j * vlen + k] = row;
          }
        }
        target_toks = impl_->sample_batch_from_gpu_bf16_logits(prows);
      }

      std::vector<std::uint32_t> accepted_vec(B, 0U);
      const std::size_t row_mh =
          impl_->cfg.dspark_target_layer_ids.size() *
          static_cast<std::size_t>(impl_->cfg.hidden_size);
      for (std::size_t j = 0; j < B; ++j) {
        auto *t = static_cast<TaskImpl *>(tasks[dec_idx[j]]);
        auto *sl = dec_slots[j];
        std::vector<std::int32_t> newly_emitted;
        std::uint32_t accepted = 0U;
        std::int32_t bonus_tok = 0;
        bool stop_hit = false;
        std::string stop_reason = "length";
        for (std::uint32_t k = 0; k < vlen; ++k) {
          const std::int32_t target_tok = target_toks[j * vlen + k];
          newly_emitted.push_back(target_tok);
          sl->prompt_and_gen_tokens.push_back(target_tok);
          ++t->generated_count;
          const bool reached_max =
              (t->generated_count >= static_cast<std::uint32_t>(t->req.max_new_tokens));
          const bool matched_stop = t->check_stop_seq(sl->prompt_and_gen_tokens);
          if (k < valid_drafts[j] && target_tok == drafted[j][k] &&
              !reached_max && !matched_stop) {
            ++accepted;
          } else {
            bonus_tok = target_tok;
            if (reached_max || matched_stop) {
              stop_hit = true;
              stop_reason = reached_max ? "length" : "stop";
            }
            break;
          }
        }
        accepted_vec[j] = accepted;
        const std::uint32_t adv = accepted + 1U;
        sl->cur_pos += static_cast<std::int32_t>(adv);
        sl->mtp_kv_seeded_pos = std::min(sl->mtp_kv_seeded_pos, sl->cur_pos - 1);
        if (!impl_->disable_context_copy) {
          t->ctx_copy.append_committed(newly_emitted);
          if (used_cc[j]) {
            t->ctx_copy.observe(accepted, valid_drafts[j]);
          }
        }
        if (valid_drafts[j] > 0U && use_conf_cut) {
          t->spec_ctrl.observe_dsv41_hybrid_round(
              0U, used_cc[j] != 0U, valid_drafts[j], accepted, blk_k, 0.0, 0.0,
              draft_confs[j]);
        }
        for (std::uint32_t i = 0; i < adv; ++i) {
          sl->kv_tokens.push_back(verify_in[j * vlen + i]);
        }
        t->pending_input_token = bonus_tok;
        if (!vout.main_hidden.empty()) {
          const std::size_t mh_row = j * vlen + accepted;
          t->pending_main_hidden.assign(
              vout.main_hidden.begin() + static_cast<std::ptrdiff_t>(mh_row * row_mh),
              vout.main_hidden.begin() + static_cast<std::ptrdiff_t>((mh_row + 1U) * row_mh));
        }
        ++t->rstats.spec_rounds;
        t->rstats.draft_proposed += valid_drafts[j];
        t->rstats.draft_accepted += accepted;
        t->rstats.draft_committed += newly_emitted.size();
        impl_->spec_rounds_total.fetch_add(1ULL, std::memory_order_relaxed);
        impl_->spec_proposal_tokens_total.fetch_add(valid_drafts[j], std::memory_order_relaxed);
        impl_->spec_accepted_tokens_total.fetch_add(accepted, std::memory_order_relaxed);
        impl_->total_tokens_emitted.fetch_add(newly_emitted.size(), std::memory_order_relaxed);
        if (t->emit_tokens.fn && !newly_emitted.empty()) {
          t->emit_tokens.fn(newly_emitted, {});
        }
        if (stop_hit ||
            (t->cancel_flags &&
             (t->cancel_flags->load(std::memory_order_acquire) & 3U) != 0U)) {
          results[dec_idx[j]] = detail::ExecutionResult{
              .kind = EventKind::finished,
              .finish_reason = stop_hit ? stop_reason : "stop",
              .request_stats = t->rstats,
          };
        }
      }
      impl_->gpu_restore_verify_state_batch(dec_slots, sps, accepted_vec, vlen);
      return results;
    }
  }
  const bool use_batch_gpu_sample =
      !all_greedy_no_pen && all_no_penalties && !impl_->disable_batch_gpu_sample;
  const bool reprime_mh =
      impl_->mtp_enabled_cfg && !impl_->disable_batch_mtp &&
      B_u <= impl_->batch_mtp_max_b && all_no_penalties;
  const auto out = impl_->run_backbone_step(
      dec_slots, dec_tokens, dec_pos, 1U, false, reprime_mh, {},
      all_greedy_no_pen, all_greedy_no_pen || use_batch_gpu_sample);
  std::vector<std::int32_t> gpu_sampled_toks;
  if (use_batch_gpu_sample) {
    std::vector<PositionSamplingRow> prows(dec_idx.size());
    for (std::size_t j = 0; j < dec_idx.size(); ++j) {
      auto *t = static_cast<TaskImpl *>(tasks[dec_idx[j]]);
      const auto &sp = t->req.sampling;
      PositionSamplingRow row{};
      row.seed = sp.seed;
      row.position = static_cast<std::uint64_t>(dec_slots[j]->cur_pos + 1);
      row.purpose = target_sampling_purpose;
      row.temperature = sp.temperature;
      row.top_p = sp.top_p;
      row.min_p = sp.min_p;
      row.top_k = static_cast<std::uint32_t>(std::max(0, sp.top_k));
      row.valid = 1U;
      prows[j] = row;
    }
    gpu_sampled_toks = impl_->sample_batch_from_gpu_bf16_logits(prows);
  }
  const std::size_t V = static_cast<std::size_t>(impl_->cfg.vocab_size);
  const std::size_t row_mh_ar =
      impl_->cfg.dspark_target_layer_ids.size() *
      static_cast<std::size_t>(impl_->cfg.hidden_size);
  for (std::size_t j = 0; j < dec_idx.size(); ++j) {
    auto *t = static_cast<TaskImpl *>(tasks[dec_idx[j]]);
    auto *sl = dec_slots[j];
    sl->cur_pos += 1;
    sl->kv_tokens.push_back(dec_tokens[j]);
    ++t->rstats.ar_steps;
    std::int32_t tok = 0;
    if (all_greedy_no_pen) {
      tok = out.argmax_tokens[j];
    } else if (use_batch_gpu_sample) {
      tok = gpu_sampled_toks[j];
    } else {
      const std::span<const float> lrow(out.logits.data() + j * V, V);
      tok = impl_->sample_row(
          lrow, t->req.sampling, static_cast<std::uint64_t>(sl->cur_pos),
          sl->prompt_and_gen_tokens);
    }
    sl->prompt_and_gen_tokens.push_back(tok);
    t->pending_input_token = tok;
    if (reprime_mh && !out.main_hidden.empty()) {
      t->pending_main_hidden.assign(
          out.main_hidden.begin() + static_cast<std::ptrdiff_t>(j * row_mh_ar),
          out.main_hidden.begin() + static_cast<std::ptrdiff_t>((j + 1U) * row_mh_ar));
    } else {
      t->pending_main_hidden.clear();
    }
    ++t->generated_count;
    impl_->total_tokens_emitted.fetch_add(1ULL, std::memory_order_relaxed);
    if (t->emit_tokens.fn) {
      t->emit_tokens.fn({tok}, {});
    }
    if (t->generated_count >= static_cast<std::uint32_t>(t->req.max_new_tokens) ||
        (t->cancel_flags &&
         (t->cancel_flags->load(std::memory_order_acquire) & 3U) != 0U) ||
        t->check_stop_seq(sl->prompt_and_gen_tokens)) {
      results[dec_idx[j]] = detail::ExecutionResult{
          .kind = EventKind::finished,
          .finish_reason =
              (t->generated_count >=
               static_cast<std::uint32_t>(t->req.max_new_tokens))
                  ? "length"
                  : "stop",
          .request_stats = t->rstats,
      };
    }
  }
  return results;
}

void DeepSeekV41Backend::populate_stats(StatsReport &stats) const {
  stats.backend_kind = "deepseek_v41_mivt25e";
  stats.max_context = static_cast<std::int32_t>(impl_->max_context);
  stats.max_concurrency = static_cast<std::int32_t>(impl_->max_concurrency);
  stats.kv_dtype = impl_->use_fp4_compress_kv ? "fp4" : "bf16";
  stats.ple_residency_effective = "nvme_shared_event_0b";
  stats.ple_table_bytes = impl_->engram_table_nvme_bytes;
  stats.ple_resident_bytes = 0ULL;
  stats.speculative_backend = impl_->mtp_enabled_cfg ? "dspark_mtp" : "none";
  stats.max_draft_tokens =
      impl_->mtp_enabled_cfg ? static_cast<std::uint32_t>(impl_->cfg.dspark_block_size)
                             : 0U;
  stats.model_execution_kind = "real_artifact_gpu";
  stats.sampling_contract_id = impl_->options.sampling_contract;
  stats.numeric_contract_id =
      impl_->row_exact_mode ? "row_exact_portable_v1" : "position_coupled_v1";
  stats.prefix_hits = impl_->prefix_hits.load(std::memory_order_relaxed);
  stats.prefix_partial_hits =
      impl_->prefix_partial_hits.load(std::memory_order_relaxed);
  stats.prefix_misses = impl_->prefix_misses.load(std::memory_order_relaxed);
  stats.prefix_restored_tokens =
      impl_->prefix_restored_tokens.load(std::memory_order_relaxed);
  {
    std::scoped_lock lock(impl_->state_mu);
    stats.prefix_cache_used_bytes = impl_->prefix_cache_used_bytes_val;
    stats.prefix_cache_pinned_bytes = impl_->prefix_cache_pinned_bytes_val;
    stats.prefix_cache_warm_bytes = impl_->prefix_cache_warm_bytes();
    stats.prefix_cache_budget_bytes = impl_->prefix_cache_budget_bytes;
    stats.prefix_cache_entries = impl_->prefix_snapshots.size();
  }
  stats.spec_rounds = impl_->spec_rounds_total.load(std::memory_order_relaxed);
  stats.spec_proposal_tokens =
      impl_->spec_proposal_tokens_total.load(std::memory_order_relaxed);
  stats.spec_accepted_tokens =
      impl_->spec_accepted_tokens_total.load(std::memory_order_relaxed);
  stats.has_vision = false;

  const std::string req_kv_mode =
      impl_->options.kv_accel_mode == KvAccelMode::kvmem
          ? "kvmem"
          : (impl_->options.kv_accel_mode == KvAccelMode::kvmem_actkv
                 ? "kvmem_actkv"
                 : (impl_->options.kv_accel_mode == KvAccelMode::actkv_lite
                        ? "actkv_lite"
                        : "off"));
  stats.kv_accel_mode = req_kv_mode;
  stats.kv_accel_active = (impl_->nvme_tier != nullptr);
  stats.kv_accel_mode_effective =
      (impl_->nvme_tier != nullptr) ? "kvmem" : "off";
  if (impl_->nvme_tier != nullptr) {
    const auto ns = impl_->nvme_tier->stats();
    stats.kvmem_offloaded_bytes =
        impl_->nvme_offloaded_bytes.load(std::memory_order_relaxed);
    stats.kvmem_written_bytes_total = ns.total_bytes_written;
    stats.kvmem_session_restores_total =
        impl_->nvme_restored_sessions.load(std::memory_order_relaxed);
  }
}

std::uint64_t DeepSeekV41Backend::resident_memory_bytes() const {
  return impl_->main_weight_bytes + impl_->mtp_weight_bytes +
         impl_->total_kv_bytes() + impl_->total_workspace_bytes() +
         impl_->prefix_cache_used_bytes_val;
}

std::string DeepSeekV41Backend::gpu_fault_error() const {
  return impl_->fault_error;
}

TrimCacheReport DeepSeekV41Backend::trim_cache(std::uint64_t target_free_bytes) {
  return impl_->trim_cache_internal(target_free_bytes);
}

TrimCacheReport DeepSeekV41Backend::clear_hot_cache(bool include_pinned) {
  (void)include_pinned;
  return trim_cache(0ULL);
}

void DeepSeekV41Backend::set_scheduler_hint(const SchedulerHint &hint) {
  impl_->scheduler_hint = hint;
}

const DeepSeekV41Config &DeepSeekV41Backend::config() const noexcept {
  return impl_->cfg;
}

std::uint64_t DeepSeekV41Backend::weight_resident_bytes() const noexcept {
  return impl_->main_weight_bytes + impl_->mtp_weight_bytes;
}

std::uint64_t DeepSeekV41Backend::engram_metal_bytes() const noexcept {
  return 0ULL; // Strictly zero GPU weight allocation for Engram tables
}

std::uint64_t DeepSeekV41Backend::kv_cache_bytes() const noexcept {
  return impl_->total_kv_bytes();
}

std::string DeepSeekV41Backend::kv_cache_mode_name() const noexcept {
  return impl_->use_fp4_compress_kv ? "fp4_e2m1_e4m3" : "bf16";
}

bool DeepSeekV41Backend::mtp_loaded() const noexcept {
  return impl_->mtp_enabled_cfg;
}

bool DeepSeekV41Backend::engram_loaded() const noexcept {
  return impl_->has_engram;
}

void DeepSeekV41Backend::set_ced_prefill_enabled(bool enabled) noexcept {
  impl_->disable_ced_prefill = !enabled;
}

bool DeepSeekV41Backend::ced_prefill_enabled() const noexcept {
  return impl_->can_ced_prefill();
}

std::uint32_t DeepSeekV41Backend::ced_tail_len() const noexcept {
  return impl_->ced_tail_len();
}

DeepSeekV41CedParityDump DeepSeekV41Backend::bench_prefill_and_dump_state(
    std::span<const std::int32_t> prompt_tokens, std::uint32_t chunk_size,
    bool capture_mtp) {
  if (prompt_tokens.empty()) {
    throw std::invalid_argument(
        "bench_prefill_and_dump_state requires non-empty prompt");
  }
  DeepSeekV41CedParityDump dump{};
  dump.ced_tail = impl_->ced_tail_len();
  dump.ced_active = impl_->can_ced_prefill();
  auto &sl = impl_->slots[0];
  impl_->ensure_slot_allocated(sl);
  impl_->reset_slot(sl);
  std::array<SlotState *, 1> sptr = {&sl};

  const std::size_t chunk_sz = std::max<std::size_t>(
      1U, chunk_size > 0U
              ? std::min(chunk_size, impl_->prefill_chunk_base)
              : DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(
                    impl_->prefill_chunk_base, 1U, prompt_tokens.size()));

  const auto tp0 = std::chrono::steady_clock::now();
  for (std::size_t off = 0; off < prompt_tokens.size();) {
    const auto ced = impl_->plan_ced_chunk(
        off, prompt_tokens.size(), chunk_sz, /*allow_ced=*/true);
    const std::uint32_t cur = ced.cur_len;
    const bool is_last = (off + cur == prompt_tokens.size());
    const bool need_mh =
        !ced.encoder_only && capture_mtp && impl_->mtp_enabled_cfg &&
        (off + cur + static_cast<std::size_t>(impl_->cfg.sliding_window) >
         prompt_tokens.size());
    std::array<std::int32_t, 1> spos = {sl.cur_pos};
    const auto sub = prompt_tokens.subspan(off, cur);
    std::span<const std::int32_t> next_sub{};
    std::int32_t next_pos = -1;
    if (!is_last) {
      const std::size_t n_off = off + cur;
      const auto n_ced = impl_->plan_ced_chunk(
          n_off, prompt_tokens.size(), chunk_sz, /*allow_ced=*/true);
      if (n_ced.cur_len > 0U) {
        next_sub = prompt_tokens.subspan(n_off, n_ced.cur_len);
        next_pos = sl.cur_pos + static_cast<std::int32_t>(cur);
      }
    }
    const auto out = impl_->run_backbone_step(
        sptr, sub, spos, cur, false, need_mh, {}, false, !is_last, next_sub,
        next_pos, ced.encoder_only);
    sl.cur_pos += static_cast<std::int32_t>(cur);
    sl.kv_tokens.insert(sl.kv_tokens.end(), sub.begin(), sub.end());
    off += cur;
    if (is_last) {
      dump.last_row_logits = out.logits;
    }
  }
  const auto tp1 = std::chrono::steady_clock::now();
  dump.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  const std::uint32_t cur_p = static_cast<std::uint32_t>(sl.cur_pos);
  const std::uint32_t win = static_cast<std::uint32_t>(impl_->cfg.sliding_window);
  const std::uint32_t hd = static_cast<std::uint32_t>(impl_->cfg.head_dim);
  const std::uint32_t n_win = std::min(cur_p, win);
  const std::int32_t mid = impl_->ced_mid_layer();
  const std::size_t L = sl.win_kv_cache.size();

  dump.decoder_win_kv.reserve(static_cast<std::size_t>(L - mid) * n_win * hd);
  for (std::size_t l = static_cast<std::size_t>(mid); l < L; ++l) {
    const float *wp = static_cast<const float *>([sl.win_kv_cache[l] contents]);
    for (std::uint32_t k = 0; k < n_win; ++k) {
      const std::uint32_t pos = cur_p - n_win + k;
      const std::uint32_t slot = pos % win;
      const float *row = wp + static_cast<std::size_t>(slot) * hd;
      dump.decoder_win_kv.insert(dump.decoder_win_kv.end(), row, row + hd);
    }
  }
  for (std::size_t l = 0; l < L; ++l) {
    const std::int32_t ratio =
        (l < impl_->cfg.compress_ratios.size()) ? impl_->cfg.compress_ratios[l] : 0;
    if (impl_->kv_owner_layer[l] == static_cast<std::int32_t>(l) && ratio > 0) {
      const std::uint32_t comp_len = cur_p / static_cast<std::uint32_t>(ratio);
      const std::size_t cbytes =
          static_cast<std::size_t>(comp_len) * impl_->compress_record_bytes;
      if (cbytes > 0U && sl.compress_kv_cache[l] != nil) {
        const auto *cp =
            static_cast<const std::uint8_t *>([sl.compress_kv_cache[l] contents]);
        dump.compress_kv_bytes.insert(dump.compress_kv_bytes.end(), cp, cp + cbytes);
      }
      if (sl.index_k_cache[l] != nil && comp_len > 0U) {
        const std::size_t ik_bytes =
            static_cast<std::size_t>(comp_len) * impl_->cfg.index_head_dim *
            sizeof(std::uint16_t);
        const auto *ip =
            static_cast<const std::uint8_t *>([sl.index_k_cache[l] contents]);
        dump.index_k_bytes.insert(dump.index_k_bytes.end(), ip, ip + ik_bytes);
      }
    }
  }
  return dump;
}

void DeepSeekV41Backend::compute_full_logits(
    std::span<const std::int32_t> tokens, std::int32_t chunk_size,
    const LogitsCallback &cb) {
  if (tokens.empty()) return;
  auto &sl = impl_->slots[0];
  impl_->ensure_slot_allocated(sl);
  impl_->reset_slot(sl);
  const std::int32_t eff_chunk = std::max(1, chunk_size);
  std::array<SlotState *, 1> sptr = {&sl};
  for (std::size_t off = 0; off < tokens.size(); off += static_cast<std::size_t>(eff_chunk)) {
    const std::uint32_t cur = static_cast<std::uint32_t>(
        std::min<std::size_t>(static_cast<std::size_t>(eff_chunk), tokens.size() - off));
    std::array<std::int32_t, 1> spos = {sl.cur_pos};
    const auto sub = tokens.subspan(off, cur);
    std::span<const std::int32_t> next_sub{};
    std::int32_t next_pos = -1;
    if (off + cur < tokens.size()) {
      const std::size_t n_off = off + cur;
      const std::size_t n_cur =
          std::min<std::size_t>(static_cast<std::size_t>(eff_chunk),
                                tokens.size() - n_off);
      next_sub = tokens.subspan(n_off, n_cur);
      next_pos = sl.cur_pos + static_cast<std::int32_t>(cur);
    }
    const auto out = impl_->run_backbone_step(
        sptr, sub, spos, cur, true, false, {}, false, false, next_sub, next_pos);
    if (cb) {
      cb(static_cast<std::int32_t>(off), static_cast<std::int32_t>(cur),
         out.logits);
    }
    sl.cur_pos += static_cast<std::int32_t>(cur);
    sl.kv_tokens.insert(sl.kv_tokens.end(), sub.begin(), sub.end());
  }
}

void DeepSeekV41Backend::probe_layer_states(
    std::span<const std::vector<std::int32_t>> docs, std::int32_t chunk_size,
    const std::filesystem::path &dump_dir) {
  std::filesystem::create_directories(dump_dir);
  Impl::ProbeDumpState state;
  state.active = true;
  impl_->probe_dump = &state;
  const auto cleanup = [&]() { impl_->probe_dump = nullptr; };
  try {
    std::uint64_t total_tokens = 0ULL;
    Json slices_j = Json::array();
    const std::int32_t eff_chunk = std::max(1, chunk_size);
    for (const auto &toks : docs) {
      const std::uint64_t start = total_tokens;
      auto &sl = impl_->slots[0];
      impl_->ensure_slot_allocated(sl);
      impl_->reset_slot(sl);
      std::array<SlotState *, 1> sptr = {&sl};
      for (std::size_t off = 0; off < toks.size();
           off += static_cast<std::size_t>(eff_chunk)) {
        const std::uint32_t cur = static_cast<std::uint32_t>(
            std::min<std::size_t>(static_cast<std::size_t>(eff_chunk),
                                  toks.size() - off));
        std::array<std::int32_t, 1> spos = {sl.cur_pos};
        const auto sub = std::span<const std::int32_t>(toks).subspan(off, cur);
        static_cast<void>(impl_->run_backbone_step(
            sptr, sub, spos, cur, true, false));
        sl.cur_pos += static_cast<std::int32_t>(cur);
        sl.kv_tokens.insert(sl.kv_tokens.end(), sub.begin(), sub.end());
      }
      total_tokens += toks.size();
      slices_j.push_back(Json::array({start, total_tokens}));
    }
    Json meta = {
        {"total_tokens", total_tokens},
        {"doc_slices", slices_j},
        {"items", Json::object()},
    };
    for (const auto &name : state.order) {
      const auto &it = state.items.at(name);
      const auto fname = name + ".bin";
      std::ofstream out(dump_dir / fname, std::ios::binary);
      out.write(reinterpret_cast<const char *>(it.accum.data()),
                static_cast<std::streamsize>(it.accum.size()));
      meta["items"][name] = {
          {"file", fname},
          {"dtype", it.dtype},
          {"rows", total_tokens},
          {"cols", it.cols},
      };
    }
    std::ofstream mout(dump_dir / "manifest.json");
    mout << meta.dump(2);
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

DeepSeekV41StepMetrics DeepSeekV41Backend::bench_prefill_and_decode(
    std::span<const std::int32_t> prompt_tokens, std::uint32_t decode_steps,
    bool use_mtp, std::uint32_t chunk_size, const SamplingSpec &sampling,
    bool reuse_prefix, bool save_prefix_snapshot) {
  if (prompt_tokens.empty()) {
    throw std::invalid_argument("bench_prefill_and_decode requires non-empty prompt");
  }
  const bool greedy_mode = (sampling.temperature <= 0.0F);
  DeepSeekV41StepMetrics m{};
  auto &sl = impl_->slots[0];
  impl_->ensure_slot_allocated(sl);
  std::size_t prefill_start = 0U;
  if (reuse_prefix && prompt_tokens.size() >= 2U) {
    std::uint64_t hit_key = 0ULL;
    std::size_t hit_len = 0U;
    {
      std::scoped_lock lock(impl_->state_mu);
      hit_len = impl_->best_ram_snapshot_len(prompt_tokens, &hit_key);
    }
    if (hit_len > 0U && hit_len < prompt_tokens.size() &&
        impl_->restore_slot_from_ram_snapshot(sl, prompt_tokens, hit_key)) {
      prefill_start = hit_len;
      m.cached_tokens = hit_len;
    } else {
      impl_->reset_slot(sl);
    }
  } else {
    impl_->reset_slot(sl);
  }
  std::array<SlotState *, 1> sptr = {&sl};

  const std::size_t chunk_sz = std::max<std::size_t>(
      1U, chunk_size > 0U
              ? std::min(chunk_size, impl_->prefill_chunk_base)
              : DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(
                    impl_->prefill_chunk_base, 1U, prompt_tokens.size()));
  std::vector<float> last_mh;
  std::int32_t next_tok = 0;

  if (impl_->profile_enabled) {
    impl_->prof.reset();
    impl_->capture_next_ar_buckets = false;
    impl_->capture_next_verify_buckets = false;
    impl_->capture_next_prefill_buckets = false;
    impl_->capture_next_batched_buckets = false;
  }

  const bool split_for_snap =
      (save_prefix_snapshot && !reuse_prefix && prompt_tokens.size() >= 2U &&
       prefill_start + 1U < prompt_tokens.size());
  const std::size_t snap_pos = split_for_snap ? (prompt_tokens.size() - 1U) : 0U;
  double snap_overhead_ms = 0.0;

  const auto tp0 = std::chrono::steady_clock::now();
  for (std::size_t off = prefill_start; off < prompt_tokens.size();) {
    std::size_t limit = prompt_tokens.size();
    if (split_for_snap && off < snap_pos) {
      limit = snap_pos;
    }
    const auto ced = impl_->plan_ced_chunk(off, limit, chunk_sz, /*allow_ced=*/true);
    const std::uint32_t cur = ced.cur_len;
    const bool is_last = (off + cur == prompt_tokens.size());
    const bool do_snap_here = (split_for_snap && off + cur == snap_pos);
    if (impl_->profile_enabled && is_last && cur > 16U) {
      impl_->capture_next_prefill_buckets = true;
    }
    const bool need_mh =
        !ced.encoder_only && use_mtp && impl_->mtp_enabled_cfg &&
        (off + cur + static_cast<std::size_t>(impl_->cfg.sliding_window) >
         prompt_tokens.size());
    std::array<std::int32_t, 1> spos = {sl.cur_pos};
    const auto sub = prompt_tokens.subspan(off, cur);
    std::span<const std::int32_t> next_sub{};
    std::int32_t next_pos = -1;
    if (!is_last) {
      const std::size_t n_off = off + cur;
      const std::size_t n_lim =
          (split_for_snap && n_off < snap_pos) ? snap_pos : prompt_tokens.size();
      const auto n_ced =
          impl_->plan_ced_chunk(n_off, n_lim, chunk_sz, /*allow_ced=*/true);
      if (n_ced.cur_len > 0U) {
        next_sub = prompt_tokens.subspan(n_off, n_ced.cur_len);
        next_pos = sl.cur_pos + static_cast<std::int32_t>(cur);
      }
    }
    const auto out = impl_->run_backbone_step(
        sptr, sub, spos, cur, false, need_mh, {}, is_last && greedy_mode,
        is_last, next_sub, next_pos, ced.encoder_only);
    sl.cur_pos += static_cast<std::int32_t>(cur);
    sl.kv_tokens.insert(sl.kv_tokens.end(), sub.begin(), sub.end());
    off += cur;
    if (do_snap_here) {
      const auto ts0 = std::chrono::steady_clock::now();
      impl_->store_snapshot_from_slot(sl, /*pin=*/false);
      const auto ts1 = std::chrono::steady_clock::now();
      snap_overhead_ms +=
          std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    }
    if (is_last) {
      if (greedy_mode) {
        next_tok = out.argmax_tokens[0];
      } else {
        const std::uint64_t pos_p = static_cast<std::uint64_t>(sl.cur_pos);
        next_tok = impl_->sample_from_gpu_bf16_logits(
            1U, sampling, std::span<const std::uint64_t>(&pos_p, 1U))[0];
      }
      if (need_mh && !out.main_hidden.empty()) {
        const std::size_t row_mh =
            impl_->cfg.dspark_target_layer_ids.size() *
            static_cast<std::size_t>(impl_->cfg.hidden_size);
        last_mh.assign(out.main_hidden.end() - static_cast<std::ptrdiff_t>(row_mh),
                       out.main_hidden.end());
      }
    }
  }
  const auto tp1 = std::chrono::steady_clock::now();
  m.prefill_ms = std::max(
      1.0e-3,
      std::chrono::duration<double, std::milli>(tp1 - tp0).count() - snap_overhead_ms);
  m.output_tokens.push_back(next_tok);
  m.tokens_emitted = 1ULL;

  const auto td0 = std::chrono::steady_clock::now();
  if (!use_mtp || !impl_->mtp_enabled_cfg) {
    for (std::uint32_t step = 0; step < decode_steps; ++step) {
      if (impl_->profile_enabled &&
          (step == 2U || (decode_steps <= 2U && step == 0U))) {
        impl_->capture_next_ar_buckets = true;
      }
      std::array<std::int32_t, 1> in_t = {next_tok};
      std::array<std::int32_t, 1> spos = {sl.cur_pos};
      const auto out = impl_->run_backbone_step(
          sptr, in_t, spos, 1U, false, false, {}, greedy_mode, true);
      sl.cur_pos += 1;
      sl.kv_tokens.push_back(next_tok);
      if (greedy_mode) {
        next_tok = out.argmax_tokens[0];
      } else {
        const std::uint64_t pos_p = static_cast<std::uint64_t>(sl.cur_pos);
        next_tok = impl_->sample_from_gpu_bf16_logits(
            1U, sampling, std::span<const std::uint64_t>(&pos_p, 1U))[0];
      }
      m.output_tokens.push_back(next_tok);
      ++m.tokens_emitted;
    }
  } else {
    auto spec_ctrl = impl_->make_dsv41_spec_controller();
    omlx::m5::detail::Dsv41ContextCopy ctx_copy;
    if (!impl_->disable_context_copy) {
      ctx_copy.init_or_sync(prompt_tokens);
      ctx_copy.append_committed(std::span<const std::int32_t>(&next_tok, 1U));
    }
    const std::uint32_t blk_k =
        static_cast<std::uint32_t>(std::max(1, impl_->cfg.dspark_block_size));
    std::uint32_t emitted = 1U;
    std::int32_t last_mh_pos = sl.cur_pos - 1;
    std::uint32_t mtp_round = 0U;
    while (emitted < decode_steps + 1U) {
      if (impl_->profile_enabled && mtp_round == 1U) {
        impl_->capture_next_verify_buckets = true;
      }
      ++mtp_round;
      const std::uint32_t rem_budget = (decode_steps + 1U) - emitted;
      const std::uint32_t ctx_room =
          (sl.cur_pos < static_cast<std::int32_t>(impl_->max_context))
              ? (impl_->max_context - static_cast<std::uint32_t>(sl.cur_pos))
              : 0U;
      if (ctx_room == 0U) break;
      const std::uint32_t ctx_k_cap = (ctx_room > 1U) ? (ctx_room - 1U) : 0U;
      const std::uint32_t max_spec_k = std::min<std::uint32_t>(
          {blk_k, std::max<std::uint32_t>(1U, rem_budget), ctx_k_cap});
      const std::uint32_t max_wide_k = std::min<std::uint32_t>(
          {omlx::m5::detail::Dsv41ContextCopy::kWideCopy,
           std::max<std::uint32_t>(1U, rem_budget), ctx_k_cap});
      std::vector<std::int32_t> drafted;
      std::vector<float> draft_conf;
      bool used_context_copy = false;
      double draft_ms_round = 0.0;
      if (!impl_->disable_context_copy && max_spec_k >= 2U) {
        auto prop = ctx_copy.propose(max_spec_k, max_wide_k);
        if (spec_ctrl.allow_dsv41_context_copy(
                0U, static_cast<std::uint32_t>(prop.tokens.size()),
                prop.match_len, max_spec_k)) {
          drafted = std::move(prop.tokens);
          used_context_copy = true;
        }
      }
      if (!used_context_copy && max_spec_k >= 1U) {
        std::uint32_t draft_k = max_spec_k;
        const bool use_conf_cut =
            !impl_->disable_confidence_cut && !impl_->disable_dynamic_k;
        if (!use_conf_cut && !impl_->disable_dynamic_k && blk_k >= 3U) {
          omlx::m5::detail::SpecSlotQuery sq{};
          sq.slot = 0U;
          sq.max_k = max_spec_k;
          sq.context_tokens = static_cast<std::uint32_t>(std::max(0, sl.cur_pos));
          sq.temperature = sampling.temperature;
          draft_k = spec_ctrl.select_single_depth(sq).k;
          if (draft_k == 0U) draft_k = blk_k;
        }
        const auto td_r0 = std::chrono::steady_clock::now();
        drafted = impl_->run_dspark_draft(
            sl, next_tok, last_mh, last_mh_pos, sampling, draft_k,
            use_conf_cut ? &draft_conf : nullptr);
        const auto td_r1 = std::chrono::steady_clock::now();
        draft_ms_round =
            std::chrono::duration<double, std::milli>(td_r1 - td_r0).count();
        if (use_conf_cut && drafted.size() > 1U) {
          const std::uint32_t cut_k = spec_ctrl.choose_dsv41_confidence_depth(
              0U, draft_conf, static_cast<std::uint32_t>(drafted.size()));
          drafted.resize(cut_k);
        }
      }
      if (!used_context_copy) {
        m.draft_ms += draft_ms_round;
      }
      ++m.spec_rounds;
      m.k_hist[std::min<std::size_t>(drafted.size(), 7U)] += 1U;
      if (impl_->profile_enabled) {
        impl_->prof.mtp_k_hist[std::min<std::size_t>(drafted.size(), 7U)] += 1U;
      }
      std::vector<std::int32_t> verify_in;
      verify_in.reserve(1U + drafted.size());
      verify_in.push_back(next_tok);
      for (std::int32_t dt : drafted) verify_in.push_back(dt);
      const std::uint32_t vlen = static_cast<std::uint32_t>(verify_in.size());
      m.m_hist[std::min<std::size_t>(vlen, 8U)] += 1U;
      std::vector<std::uint32_t> row_idxs(vlen);
      std::iota(row_idxs.begin(), row_idxs.end(), 0U);
      m.draft_proposed += drafted.size();
      if (used_context_copy) {
        ++m.context_copy_rounds;
        m.context_copy_proposed += drafted.size();
        if (impl_->profile_enabled) {
          ++impl_->prof.cc_rounds;
          impl_->prof.cc_proposed += drafted.size();
        }
      }

      const std::uint32_t sp = static_cast<std::uint32_t>(sl.cur_pos);
      impl_->gpu_save_verify_state(sl, sp, vlen);
      std::array<std::int32_t, 1> spos = {sl.cur_pos};
      const auto tv0 = std::chrono::steady_clock::now();
      const auto vout = impl_->run_backbone_step(
          sptr, verify_in, spos, vlen, false, true, row_idxs, greedy_mode, true);
      const auto tv1 = std::chrono::steady_clock::now();
      const double verify_ms_round =
          std::chrono::duration<double, std::milli>(tv1 - tv0).count();
      m.verify_ms += verify_ms_round;
      m.verify_unique_experts_sum += vout.verify_unique_experts_avg;
      m.verify_read_bytes_total += vout.verify_read_bytes;
      m.verify_routed_bytes_total += vout.verify_routed_bytes;

      std::vector<std::int32_t> target_toks(vlen);
      if (greedy_mode) {
        target_toks = vout.argmax_tokens;
      } else {
        std::vector<std::uint64_t> positions(vlen);
        for (std::uint32_t k = 0; k < vlen; ++k) {
          positions[k] = static_cast<std::uint64_t>(
              sl.cur_pos + static_cast<std::int32_t>(k) + 1);
        }
        target_toks = impl_->sample_from_gpu_bf16_logits(vlen, sampling, positions);
      }

      std::uint32_t accepted = 0U;
      std::int32_t bonus_tok = 0;
      std::vector<std::int32_t> newly_emitted;
      newly_emitted.reserve(drafted.size() + 1U);
      for (std::uint32_t k = 0; k < vlen; ++k) {
        const std::int32_t target_tok = target_toks[k];
        if (k < drafted.size() && target_tok == drafted[k] &&
            emitted + accepted + 1U < decode_steps + 1U) {
          m.output_tokens.push_back(target_tok);
          newly_emitted.push_back(target_tok);
          ++accepted;
        } else {
          bonus_tok = target_tok;
          break;
        }
      }
      m.draft_accepted += accepted;
      if (used_context_copy) {
        m.context_copy_accepted += accepted;
        if (impl_->profile_enabled) {
          impl_->prof.cc_accepted += accepted;
        }
      }
      if (accepted < drafted.size()) {
        impl_->gpu_restore_verify_state(sl, sp, accepted, vlen);
      }
      const std::uint32_t advance_pos = accepted + 1U;
      sl.cur_pos += static_cast<std::int32_t>(advance_pos);
      sl.mtp_kv_seeded_pos = std::min(sl.mtp_kv_seeded_pos, sl.cur_pos - 1);
      if (!drafted.empty()) {
        if (!impl_->disable_confidence_cut && !impl_->disable_dynamic_k) {
          spec_ctrl.observe_dsv41_hybrid_round(
              0U, used_context_copy, static_cast<std::uint32_t>(drafted.size()),
              accepted, blk_k, draft_ms_round, verify_ms_round, draft_conf);
        } else if (!impl_->disable_dynamic_k && !used_context_copy) {
          const bool unclipped = (emitted + accepted + 1U < decode_steps + 1U);
          spec_ctrl.observe_round(
              0U, static_cast<std::uint32_t>(drafted.size()), accepted, unclipped,
              draft_ms_round, verify_ms_round, 0.45, vlen, false, 1U);
        }
      }
      for (std::uint32_t i = 0; i < advance_pos; ++i) {
        sl.kv_tokens.push_back(verify_in[i]);
      }
      last_mh_pos = sl.cur_pos - 1;
      const std::size_t row_mh =
          impl_->cfg.dspark_target_layer_ids.size() *
          static_cast<std::size_t>(impl_->cfg.hidden_size);
      if (!vout.main_hidden.empty()) {
        last_mh.assign(
            vout.main_hidden.begin() + static_cast<std::ptrdiff_t>(accepted * row_mh),
            vout.main_hidden.begin() + static_cast<std::ptrdiff_t>((accepted + 1U) * row_mh));
      }
      if (emitted + accepted < decode_steps + 1U) {
        m.output_tokens.push_back(bonus_tok);
        newly_emitted.push_back(bonus_tok);
        next_tok = bonus_tok;
        emitted += accepted + 1U;
      } else {
        emitted += accepted;
      }
      if (!impl_->disable_context_copy) {
        ctx_copy.append_committed(newly_emitted);
        if (used_context_copy) {
          ctx_copy.observe(accepted, static_cast<std::uint32_t>(drafted.size()));
        }
      }
    }
    m.tokens_emitted = m.output_tokens.size();
  }
  const auto td1 = std::chrono::steady_clock::now();
  m.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  m.kv_cache_bytes = impl_->total_kv_bytes();
  m.workspace_bytes = impl_->total_workspace_bytes();
  m.engram_metal_bytes = 0ULL;
  if (impl_->profile_enabled) {
    const char *mode_str = (use_mtp && impl_->mtp_enabled_cfg) ? "mtp" : "ar";
    m.profile_json = impl_->format_profile_json(mode_str, m);
    std::fprintf(stderr, "[dsv41-profile] %s\n", m.profile_json.c_str());
  }
  return m;
}

DeepSeekV41StepMetrics DeepSeekV41Backend::bench_batched_decode(
    std::uint32_t batch_size, std::span<const std::int32_t> shared_prompt_tokens,
    std::uint32_t decode_steps, bool use_mtp, std::uint32_t chunk_size) {
  std::vector<std::vector<std::int32_t>> plist(
      batch_size, std::vector<std::int32_t>(shared_prompt_tokens.begin(),
                                            shared_prompt_tokens.end()));
  return bench_batched_decode_distinct(plist, decode_steps, use_mtp, chunk_size);
}

DeepSeekV41StepMetrics DeepSeekV41Backend::bench_batched_decode_distinct(
    std::span<const std::vector<std::int32_t>> prompt_tokens_list,
    std::uint32_t decode_steps, bool use_mtp, std::uint32_t chunk_size) {
  const std::uint32_t batch_size = static_cast<std::uint32_t>(prompt_tokens_list.size());
  if (batch_size == 0U || batch_size > impl_->max_concurrency) {
    throw std::invalid_argument("batch_size exceeds configured max_concurrency");
  }
  std::uint64_t total_prompt_tokens = 0ULL;
  for (std::uint32_t b = 0; b < batch_size; ++b) {
    if (prompt_tokens_list[b].empty()) {
      throw std::invalid_argument("bench_batched_decode_distinct requires non-empty prompts");
    }
    total_prompt_tokens += prompt_tokens_list[b].size();
  }
  DeepSeekV41StepMetrics m{};
  std::vector<SlotState *> bslots(batch_size);
  std::vector<std::int32_t> cur_toks(batch_size, 0);
  const std::uint32_t blk_k =
      static_cast<std::uint32_t>(std::max(1, impl_->cfg.dspark_block_size));
  const std::uint32_t b_k_cap =
      (batch_size == 2U) ? impl_->batch_mtp_k_b2
                         : ((batch_size == 3U) ? 1U
                                               : ((batch_size == 4U) ? impl_->batch_mtp_k_b4 : 0U));
  const std::uint32_t safe_k_cap =
      (batch_size >= 2U && 8U / batch_size >= 2U)
          ? std::min<std::uint32_t>({b_k_cap, blk_k, (8U / batch_size) - 1U})
          : 0U;
  const bool run_bmtp =
      use_mtp && impl_->mtp_enabled_cfg && !impl_->disable_batch_mtp &&
      batch_size >= 2U && batch_size <= impl_->batch_mtp_max_b && safe_k_cap >= 1U;
  const std::size_t row_mh =
      impl_->cfg.dspark_target_layer_ids.size() *
      static_cast<std::size_t>(impl_->cfg.hidden_size);
  std::vector<std::vector<float>> pending_mh(batch_size);
  std::vector<omlx::m5::detail::Dsv41ContextCopy> ccs(batch_size);
  std::vector<omlx::m5::detail::AdaptiveSpecController> ctrls;
  if (run_bmtp) {
    ctrls.reserve(batch_size);
    for (std::uint32_t b = 0; b < batch_size; ++b) {
      ctrls.push_back(impl_->make_dsv41_spec_controller());
    }
  }

  const std::size_t eff_chunk = std::max<std::size_t>(
      1U, chunk_size > 0U
              ? std::min(chunk_size, impl_->prefill_chunk_base)
              : DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(
                    impl_->prefill_chunk_base, batch_size, total_prompt_tokens));
  const auto tp0 = std::chrono::steady_clock::now();
  for (std::uint32_t b = 0; b < batch_size; ++b) {
    auto &sl = impl_->slots[b];
    impl_->ensure_slot_allocated(sl);
    impl_->reset_slot(sl);
    bslots[b] = &sl;
    std::array<SlotState *, 1> sptr = {&sl};
    const auto &prompt = prompt_tokens_list[b];
    for (std::size_t off = 0; off < prompt.size();) {
      const auto ced = impl_->plan_ced_chunk(
          off, prompt.size(), eff_chunk, /*allow_ced=*/true);
      const std::uint32_t cur = ced.cur_len;
      const bool is_last = (off + cur == prompt.size());
      std::array<std::int32_t, 1> spos = {sl.cur_pos};
      const std::span<const std::int32_t> sub(prompt.data() + off, cur);
      const auto out = impl_->run_backbone_step(
          sptr, sub, spos, cur, false, run_bmtp && is_last, {}, is_last, is_last,
          {}, -1, ced.encoder_only);
      sl.cur_pos += static_cast<std::int32_t>(cur);
      sl.kv_tokens.insert(sl.kv_tokens.end(), sub.begin(), sub.end());
      off += cur;
      if (is_last) {
        cur_toks[b] = out.argmax_tokens[0];
        m.output_tokens.push_back(cur_toks[b]);
        if (run_bmtp) {
          sl.prompt_and_gen_tokens.assign(prompt.begin(), prompt.end());
          sl.prompt_and_gen_tokens.push_back(cur_toks[b]);
          if (!impl_->disable_context_copy) {
            ccs[b].reset();
            ccs[b].init_or_sync(sl.prompt_and_gen_tokens);
          }
          if (!out.main_hidden.empty()) {
            pending_mh[b].assign(
                out.main_hidden.end() - static_cast<std::ptrdiff_t>(row_mh),
                out.main_hidden.end());
          }
        }
      }
    }
  }
  const auto tp1 = std::chrono::steady_clock::now();
  m.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  if (impl_->profile_enabled) {
    impl_->prof.reset();
    impl_->capture_next_ar_buckets = false;
    impl_->capture_next_verify_buckets = false;
    impl_->capture_next_prefill_buckets = false;
    impl_->capture_next_batched_buckets = false;
  }

  const auto td0 = std::chrono::steady_clock::now();
  if (run_bmtp) {
    std::vector<std::uint32_t> gen_cnt(batch_size, 0U);
    const bool use_conf_cut =
        !impl_->disable_confidence_cut && !impl_->disable_dynamic_k;
    std::uint32_t round_i = 0U;
    while (true) {
      bool all_done = true;
      for (std::uint32_t b = 0; b < batch_size; ++b) {
        if (gen_cnt[b] < decode_steps) all_done = false;
      }
      if (all_done) break;
      if (impl_->profile_enabled &&
          (round_i == 2U || (decode_steps <= 4U && round_i == 0U))) {
        impl_->capture_next_batched_buckets = true;
      }
      std::vector<std::vector<std::int32_t>> drafted(batch_size);
      std::vector<std::vector<float>> draft_confs(batch_size);
      std::vector<std::uint8_t> used_cc(batch_size, 0U);
      std::vector<std::size_t> d_idx;
      std::vector<SlotState *> d_slots;
      std::vector<std::int32_t> d_seeds, d_sps;
      std::vector<std::span<const float>> d_mh;
      std::vector<SamplingSpec> d_samp;
      for (std::uint32_t b = 0; b < batch_size; ++b) {
        if (!impl_->disable_context_copy && safe_k_cap >= 2U) {
          ccs[b].init_or_sync(bslots[b]->prompt_and_gen_tokens);
          auto prop = ccs[b].propose(safe_k_cap, safe_k_cap);
          if (ctrls[b].allow_dsv41_context_copy(
                  0U, static_cast<std::uint32_t>(prop.tokens.size()),
                  prop.match_len, safe_k_cap)) {
            drafted[b] = std::move(prop.tokens);
            if (drafted[b].size() > safe_k_cap) drafted[b].resize(safe_k_cap);
            used_cc[b] = 1U;
          }
        }
        if (!used_cc[b]) {
          d_idx.push_back(b);
          d_slots.push_back(bslots[b]);
          d_seeds.push_back(cur_toks[b]);
          d_mh.push_back(pending_mh[b]);
          d_sps.push_back(bslots[b]->cur_pos - 1);
          d_samp.push_back(SamplingSpec{});
        }
      }
      if (!d_idx.empty()) {
        std::vector<std::vector<float>> confs;
        auto dout = impl_->run_dspark_draft_batch(
            d_slots, d_seeds, d_mh, d_sps, d_samp, safe_k_cap,
            use_conf_cut ? &confs : nullptr);
        for (std::size_t a = 0; a < d_idx.size(); ++a) {
          const std::size_t b = d_idx[a];
          drafted[b] = std::move(dout[a]);
          if (use_conf_cut) {
            draft_confs[b] = std::move(confs[a]);
            if (drafted[b].size() > 1U) {
              const std::uint32_t ck = ctrls[b].choose_dsv41_confidence_depth(
                  0U, draft_confs[b], static_cast<std::uint32_t>(drafted[b].size()));
              drafted[b].resize(std::min(ck, safe_k_cap));
            }
          }
        }
      }
      std::uint32_t k_common = 0U;
      for (std::uint32_t b = 0; b < batch_size; ++b)
        k_common = std::max(k_common, static_cast<std::uint32_t>(drafted[b].size()));
      if (k_common == 0U) k_common = 1U;
      for (std::uint32_t b = 0; b < batch_size; ++b) {
        const std::uint32_t room =
            (bslots[b]->cur_pos < static_cast<std::int32_t>(impl_->max_context))
                ? (impl_->max_context - static_cast<std::uint32_t>(bslots[b]->cur_pos))
                : 0U;
        const std::uint32_t ctx_k = (room > 1U) ? (room - 1U) : 0U;
        k_common = std::min(k_common, ctx_k);
      }
      if (k_common == 0U) break;
      const std::uint32_t vlen = k_common + 1U;
      std::vector<std::uint32_t> valid_d(batch_size, 0U), sps(batch_size, 0U);
      std::vector<std::int32_t> bpos(batch_size, 0), verify_in(batch_size * vlen, 0);
      std::vector<std::uint32_t> all_idxs(batch_size * vlen);
      for (std::uint32_t b = 0; b < batch_size; ++b) {
        if (drafted[b].size() > k_common) drafted[b].resize(k_common);
        valid_d[b] = static_cast<std::uint32_t>(drafted[b].size());
        bpos[b] = bslots[b]->cur_pos;
        sps[b] = static_cast<std::uint32_t>(bslots[b]->cur_pos);
        verify_in[b * vlen] = cur_toks[b];
        for (std::uint32_t k = 0; k < k_common; ++k)
          verify_in[b * vlen + 1U + k] = (k < valid_d[b]) ? drafted[b][k] : cur_toks[b];
        for (std::uint32_t k = 0; k < vlen; ++k)
          all_idxs[b * vlen + k] = b * vlen + k;
      }
      impl_->gpu_save_verify_state_batch(bslots, sps, vlen);
      const auto vout = impl_->run_backbone_step(
          bslots, verify_in, bpos, vlen, false, true, all_idxs, true, true);
      std::vector<std::uint32_t> acc_vec(batch_size, 0U);
      for (std::uint32_t b = 0; b < batch_size; ++b) {
        std::uint32_t acc = 0U;
        std::vector<std::int32_t> newly;
        std::int32_t bonus = 0;
        for (std::uint32_t k = 0; k < vlen; ++k) {
          const std::int32_t tt = vout.argmax_tokens[b * vlen + k];
          newly.push_back(tt);
          bslots[b]->prompt_and_gen_tokens.push_back(tt);
          ++gen_cnt[b];
          m.output_tokens.push_back(tt);
          if (k < valid_d[b] && tt == drafted[b][k]) {
            ++acc;
          } else {
            bonus = tt;
            break;
          }
        }
        acc_vec[b] = acc;
        const std::uint32_t adv = acc + 1U;
        bslots[b]->cur_pos += static_cast<std::int32_t>(adv);
        bslots[b]->mtp_kv_seeded_pos =
            std::min(bslots[b]->mtp_kv_seeded_pos, bslots[b]->cur_pos - 1);
        for (std::uint32_t i = 0; i < adv; ++i)
          bslots[b]->kv_tokens.push_back(verify_in[b * vlen + i]);
        if (!impl_->disable_context_copy) {
          ccs[b].append_committed(newly);
          if (used_cc[b]) ccs[b].observe(acc, valid_d[b]);
        }
        if (valid_d[b] > 0U && use_conf_cut) {
          ctrls[b].observe_dsv41_hybrid_round(
              0U, used_cc[b] != 0U, valid_d[b], acc, blk_k, 0.0, 0.0,
              draft_confs[b]);
        }
        cur_toks[b] = bonus;
        if (!vout.main_hidden.empty()) {
          const std::size_t mh_r = b * vlen + acc;
          pending_mh[b].assign(
              vout.main_hidden.begin() + static_cast<std::ptrdiff_t>(mh_r * row_mh),
              vout.main_hidden.begin() + static_cast<std::ptrdiff_t>((mh_r + 1U) * row_mh));
        }
        ++m.spec_rounds;
        m.draft_proposed += valid_d[b];
        m.draft_accepted += acc;
      }
      impl_->gpu_restore_verify_state_batch(bslots, sps, acc_vec, vlen);
      ++round_i;
    }
  } else {
    for (std::uint32_t s = 0; s < decode_steps; ++s) {
      if (impl_->profile_enabled &&
          (s == 2U || (decode_steps <= 2U && s == 0U))) {
        impl_->capture_next_batched_buckets = true;
      }
      std::vector<std::int32_t> bpos(batch_size);
      for (std::uint32_t b = 0; b < batch_size; ++b) bpos[b] = bslots[b]->cur_pos;
      const auto out = impl_->run_backbone_step(
          bslots, cur_toks, bpos, 1U, false, false, {}, true, true);
      for (std::uint32_t b = 0; b < batch_size; ++b) {
        bslots[b]->cur_pos += 1;
        bslots[b]->kv_tokens.push_back(cur_toks[b]);
        cur_toks[b] = out.argmax_tokens[b];
        m.output_tokens.push_back(cur_toks[b]);
      }
    }
  }
  const auto td1 = std::chrono::steady_clock::now();
  m.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  m.tokens_emitted = m.output_tokens.size();
  m.kv_cache_bytes = impl_->total_kv_bytes();
  m.workspace_bytes = impl_->total_workspace_bytes();
  m.engram_metal_bytes = 0ULL;
  if (impl_->profile_enabled) {
    m.profile_json = impl_->format_profile_json("batched_distinct", m);
    std::fprintf(stderr, "[dsv41-profile] %s\n", m.profile_json.c_str());
  }
  return m;
}

DeepSeekV41PrefillBucketsReport DeepSeekV41Backend::bench_prefill_buckets(
    std::span<const std::int32_t> prompt_tokens, std::uint32_t chunk_size) {
  if (prompt_tokens.empty()) {
    throw std::invalid_argument("bench_prefill_buckets requires non-empty prompt");
  }
  DeepSeekV41PrefillBucketsReport rep{};
  rep.prompt_len = static_cast<std::uint32_t>(prompt_tokens.size());
  rep.ced_active = impl_->can_ced_prefill();
  rep.ced_tail = impl_->ced_tail_len();

  const std::size_t chunk_sz = std::max<std::size_t>(
      1U, chunk_size > 0U
              ? std::min(chunk_size, impl_->prefill_chunk_base)
              : DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(
                    impl_->prefill_chunk_base, 1U, prompt_tokens.size()));
  rep.chunk_size = static_cast<std::uint32_t>(chunk_sz);

  struct PlannedChunk {
    std::size_t off;
    std::uint32_t len;
    bool encoder_only;
  };
  std::vector<PlannedChunk> plan;
  for (std::size_t off = 0; off < prompt_tokens.size();) {
    const auto ced = impl_->plan_ced_chunk(off, prompt_tokens.size(), chunk_sz, true);
    plan.push_back({off, ced.cur_len, ced.encoder_only});
    off += ced.cur_len;
  }

  // Pass 1: clean unprofiled timing
  const bool saved_prof = impl_->profile_enabled;
  impl_->profile_enabled = false;
  auto &sl = impl_->slots[0];
  impl_->ensure_slot_allocated(sl);
  impl_->reset_slot(sl);
  std::array<SlotState *, 1> sptr = {&sl};

  const auto tp0 = std::chrono::steady_clock::now();
  for (std::size_t ci = 0; ci < plan.size(); ++ci) {
    const auto &pc = plan[ci];
    const bool is_last = (ci + 1U == plan.size());
    std::array<std::int32_t, 1> spos = {sl.cur_pos};
    const auto sub = prompt_tokens.subspan(pc.off, pc.len);
    std::span<const std::int32_t> next_sub{};
    std::int32_t next_pos = -1;
    if (!is_last) {
      next_sub = prompt_tokens.subspan(plan[ci + 1U].off, plan[ci + 1U].len);
      next_pos = sl.cur_pos + static_cast<std::int32_t>(pc.len);
    }
    static_cast<void>(impl_->run_backbone_step(
        sptr, sub, spos, pc.len, false, false, {}, is_last, is_last,
        next_sub, next_pos, pc.encoder_only));
    sl.cur_pos += static_cast<std::int32_t>(pc.len);
    sl.kv_tokens.insert(sl.kv_tokens.end(), sub.begin(), sub.end());
  }
  const auto tp1 = std::chrono::steady_clock::now();
  rep.unprofiled_prefill_ms =
      std::max(1.0e-3, std::chrono::duration<double, std::milli>(tp1 - tp0).count());
  rep.unprofiled_pp_tok_s =
      (static_cast<double>(prompt_tokens.size()) * 1000.0) / rep.unprofiled_prefill_ms;

  // Choose middle encoder-only chunk (or middle chunk if CED off) and last chunk
  std::size_t enc_count = 0U;
  for (const auto &pc : plan) {
    if (pc.encoder_only) ++enc_count;
  }
  std::size_t mid_ci = plan.size() / 2U;
  if (enc_count > 0U) {
    const std::size_t target_enc = enc_count / 2U;
    std::size_t seen = 0U;
    for (std::size_t ci = 0; ci < plan.size(); ++ci) {
      if (plan[ci].encoder_only) {
        if (seen == target_enc) {
          mid_ci = ci;
          break;
        }
        ++seen;
      }
    }
  }
  const std::size_t last_ci = plan.size() - 1U;

  auto fill_chunk_metrics = [&](DeepSeekV41PrefillChunkBuckets &dst,
                                std::size_t ci, const PlannedChunk &pc) {
    const auto &bs = impl_->prof.prefill;
    dst.valid = true;
    dst.chunk_idx = static_cast<std::uint32_t>(ci);
    dst.chunk_off = static_cast<std::uint32_t>(pc.off);
    dst.chunk_rows = pc.len;
    dst.layers_executed = static_cast<std::uint32_t>(
        pc.encoder_only ? impl_->ced_mid_layer() : impl_->cfg.num_hidden_layers);
    dst.encoder_only = pc.encoder_only;
    dst.wall_ms = bs.buckets_wall_ms;
    dst.gpu_ms = bs.buckets_gpu_ms;
    dst.engram_io_ms = bs.buckets_engram_io_ms;
    dst.buckets_ms = bs.buckets_ms;

    const double M = static_cast<double>(pc.len);
    const double H = static_cast<double>(impl_->cfg.hidden_size);
    const double I = static_cast<double>(impl_->cfg.moe_intermediate_size);
    const double K = static_cast<double>(impl_->cfg.num_experts_per_tok);
    const double E = static_cast<double>(std::max(1, impl_->cfg.n_routed_experts));
    const double L_ex = static_cast<double>(dst.layers_executed);
    const double nh = static_cast<double>(impl_->cfg.num_attention_heads);
    const double hd = static_cast<double>(impl_->cfg.head_dim);
    const double ql = static_cast<double>(impl_->cfg.q_lora_rank);
    const double o_in = static_cast<double>(impl_->cfg.o_groups * impl_->cfg.o_lora_rank);
    const double inh = static_cast<double>(impl_->cfg.index_n_heads);
    const double ihd = static_cast<double>(impl_->cfg.index_head_dim);
    const double win = static_cast<double>(impl_->cfg.sliding_window);
    const double pos_mid = static_cast<double>(pc.off) + 0.5 * M;
    const double avg_comp = std::min(static_cast<double>(impl_->cfg.index_topk),
                                     std::max(1.0, pos_mid));
    const double eff_keys = std::min(pos_mid, win) + avg_comp;
    const double u_chunk = E * (1.0 - std::pow(1.0 - K / E, M));

    double avg_exp_bytes = 0.0;
    for (std::uint32_t l = 0; l < dst.layers_executed; ++l) {
      avg_exp_bytes += static_cast<double>(impl_->routed_expert_bytes_per_layer[l]);
    }
    if (dst.layers_executed > 0U) avg_exp_bytes /= L_ex;
    std::uint32_t n_eng_exec = 0U;
    std::uint32_t n_idx_exec = 0U;
    for (std::uint32_t l = 0; l < dst.layers_executed; ++l) {
      if (impl_->engram_slot_of_layer[l] >= 0) ++n_eng_exec;
      if (impl_->layers[l].has_indexer) ++n_idx_exec;
    }

    std::array<double, 9> flops{};
    std::array<double, 9> bytes{};
    // 0: mla_proj
    flops[0] = L_ex * 2.0 * M * (H * ql + ql * nh * hd + H * hd + nh * hd * (o_in / std::max(1.0, static_cast<double>(impl_->cfg.o_groups))) + o_in * H);
    bytes[0] = L_ex * static_cast<double>(impl_->avg_mla_proj_bytes_per_layer);
    // 1: indexer (score QK across active indexer layers)
    flops[1] = static_cast<double>(n_idx_exec) * 2.0 * M * inh * ihd * std::max(1.0, pos_mid);
    bytes[1] = static_cast<double>(n_idx_exec) * M * std::max(1.0, pos_mid) * ihd * 2.0;
    // 2: csa2_attn
    flops[2] = L_ex * 4.0 * M * nh * eff_keys * hd;
    bytes[2] = L_ex * (M * nh * hd * 4.0 + M * eff_keys * hd * 0.5625);
    // 3: hc_rmsnorm
    flops[3] = L_ex * 4.0 * M * static_cast<double>(impl_->cfg.hc_mult) * H * 6.0;
    bytes[3] = L_ex * static_cast<double>(impl_->avg_hc_bytes_per_layer) +
               L_ex * 4.0 * M * static_cast<double>(impl_->cfg.hc_mult) * H * 4.0;
    // 4: shared_expert
    flops[4] = L_ex * 6.0 * M * H * I;
    bytes[4] = L_ex * static_cast<double>(impl_->avg_shared_bytes_per_layer);
    // 5: routed_moe
    flops[5] = L_ex * 6.0 * M * K * H * I;
    bytes[5] = L_ex * u_chunk * avg_exp_bytes;
    // 6: engram
    const double e_cols = static_cast<double>(std::max(1, impl_->hash_table.n_hash_cols));
    const double ehd = static_cast<double>(impl_->cfg.engram_head_dim);
    flops[6] = static_cast<double>(n_eng_exec) * 2.0 * M * e_cols * ehd * H;
    bytes[6] = static_cast<double>(n_eng_exec) *
               (static_cast<double>(impl_->avg_engram_proj_bytes_per_layer) +
                M * e_cols * ehd * 2.0);
    // 7: lm_head (last row only on prefill)
    flops[7] = pc.encoder_only ? 0.0 : (2.0 * H * static_cast<double>(impl_->cfg.vocab_size));
    bytes[7] = pc.encoder_only ? 0.0 : static_cast<double>(impl_->lm_head_weight_bytes);

    for (std::size_t i = 0; i < 9U; ++i) {
      const double sec = dst.buckets_ms[i] * 1.0e-3;
      dst.buckets_bytes_gb[i] = bytes[i] * 1.0e-9;
      if (sec > 1.0e-6) {
        dst.buckets_tflops[i] = (flops[i] * 1.0e-12) / sec;
        dst.buckets_gb_s[i] = (bytes[i] * 1.0e-9) / sec;
      }
    }
  };

  // Pass 2: profile only mid_ci and last_ci
  impl_->profile_enabled = true;
  impl_->reset_slot(sl);
  for (std::size_t ci = 0; ci < plan.size(); ++ci) {
    const auto &pc = plan[ci];
    const bool is_last = (ci + 1U == plan.size());
    const bool capture_here = (ci == mid_ci || ci == last_ci);
    if (capture_here) {
      impl_->prof.reset();
      impl_->capture_next_prefill_buckets = true;
    } else {
      impl_->capture_next_prefill_buckets = false;
    }
    std::array<std::int32_t, 1> spos = {sl.cur_pos};
    const auto sub = prompt_tokens.subspan(pc.off, pc.len);
    std::span<const std::int32_t> next_sub{};
    std::int32_t next_pos = -1;
    if (!is_last) {
      next_sub = prompt_tokens.subspan(plan[ci + 1U].off, plan[ci + 1U].len);
      next_pos = sl.cur_pos + static_cast<std::int32_t>(pc.len);
    }
    static_cast<void>(impl_->run_backbone_step(
        sptr, sub, spos, pc.len, false, false, {}, is_last, is_last,
        next_sub, next_pos, pc.encoder_only));
    sl.cur_pos += static_cast<std::int32_t>(pc.len);
    sl.kv_tokens.insert(sl.kv_tokens.end(), sub.begin(), sub.end());
    if (capture_here) {
      if (ci == mid_ci) {
        fill_chunk_metrics(rep.mid_chunk, ci, pc);
      }
      if (ci == last_ci) {
        fill_chunk_metrics(rep.last_chunk, ci, pc);
      }
    }
  }
  impl_->profile_enabled = saved_prof;
  impl_->capture_next_prefill_buckets = false;
  return rep;
}

} // namespace omlx::m5::dsv41
