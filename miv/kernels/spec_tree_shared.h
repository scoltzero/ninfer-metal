#ifndef OMLX_SPEC_TREE_SHARED_H
#define OMLX_SPEC_TREE_SHARED_H

// [MODEL:Qwen3.8-27B] Shared POD definitions for 16-row hybrid DFlash2 + PLD
// speculative tree construction, verification, and accepted-path folding.

#ifdef __METAL_VERSION__

#define OMLX_ST_U32 uint
#define OMLX_ST_U16 ushort
#define OMLX_ST_U64 ulong
#define OMLX_ST_INIT(v)
#define OMLX_ST_INIT_ARR()

#else // !__METAL_VERSION__

#include <cstdint>

namespace omlx::m5 {

#define OMLX_ST_U32 std::uint32_t
#define OMLX_ST_U16 std::uint16_t
#define OMLX_ST_U64 std::uint64_t
#define OMLX_ST_INIT(v) = (v)
#define OMLX_ST_INIT_ARR() = {}

#endif // __METAL_VERSION__

struct SpecTreeRow {
  OMLX_ST_U32 anc_mask OMLX_ST_INIT(1U);
  OMLX_ST_U16 parent OMLX_ST_INIT(0xFFFFU);
  OMLX_ST_U16 depth OMLX_ST_INIT(0U);
};

struct HybridTreeBuildParams {
  OMLX_ST_U32 anchor OMLX_ST_INIT(0U);
  OMLX_ST_U32 base_rope_pos OMLX_ST_INIT(0U);
  OMLX_ST_U32 base_kv_pos OMLX_ST_INIT(0U);
  OMLX_ST_U32 vocab OMLX_ST_INIT(0U);
  OMLX_ST_U32 top_k OMLX_ST_INIT(16U);
  OMLX_ST_U32 max_width OMLX_ST_INIT(16U);
  OMLX_ST_U32 max_depth OMLX_ST_INIT(15U);
  OMLX_ST_U32 max_children OMLX_ST_INIT(4U);
  OMLX_ST_U32 pld_count OMLX_ST_INIT(0U);
  OMLX_ST_U32 pld_match_order OMLX_ST_INIT(0U);
  OMLX_ST_U32 pld_from_generated OMLX_ST_INIT(0U);
  // [MODEL:Qwen3.8-27B] Stage 8B: Packed empirical counts [s0_acc, s0_prop, cont_acc, cont_prop]
  // when SAM PLD is active (legacy raw_count otherwise).
  OMLX_ST_U32 pld_raw_count OMLX_ST_INIT(0U);
  float temperature OMLX_ST_INIT(0.0F);
  float top_p OMLX_ST_INIT(1.0F);
  float min_p OMLX_ST_INIT(0.0F);
  float gumbel_sigma OMLX_ST_INIT(0.85F);
  OMLX_ST_U32 sample_top_k OMLX_ST_INIT(0U);
  // [MODEL:Qwen3.8-27B] Stage 7/8/8B: [0..7]=dflash_max_depth (0->max_depth),
  // bit8=disable_short_4gram_pld, bit9=disable_stage8_scoring,
  // bit10=disable_wi83_pld, bit11=in_thinking_phase, bit12=disable_sam_pld
  OMLX_ST_U32 dflash_max_depth OMLX_ST_INIT(0U);
  OMLX_ST_U64 seed OMLX_ST_INIT(0ULL);
  OMLX_ST_U64 purpose OMLX_ST_INIT(0ULL);
  OMLX_ST_U32 pld_tokens[16] OMLX_ST_INIT_ARR();
  // [MODEL:Qwen3.8-27B] Stage 8B (WI8B.2): Secondary PLD fork chain for tree-mode branching.
  OMLX_ST_U32 pld_alt_count OMLX_ST_INIT(0U);
  OMLX_ST_U32 pld_alt_fork_depth OMLX_ST_INIT(0U);
  OMLX_ST_U32 pld_alt_match_order OMLX_ST_INIT(0U);
  OMLX_ST_U32 pld_alt_from_generated OMLX_ST_INIT(0U);
  OMLX_ST_U32 pld_alt_tokens[16] OMLX_ST_INIT_ARR();
};

#undef OMLX_ST_U32
#undef OMLX_ST_U16
#undef OMLX_ST_U64
#undef OMLX_ST_INIT
#undef OMLX_ST_INIT_ARR

// Qwen4TreeNodeObs::pos_and_flags layout:
//   bits  0..4 : depth (1..15)
//   bits  8..12: parent (0..15)
//   bits 16..20: cand_idx (0..19 for draft candidate, 31 for suffix-only)
//   bits 21..23: draw_ord (0..3 Plackett-Luce draw order, 7 for suffix-only)
//   bit  29    : suffix_only (0x20000000u: suffix child not yet joined by draft)
//   bit  30    : on_suffix  (0x40000000u)
//   bit  31    : valid      (0x80000000u)
struct Qwen4TreeNodeObs {
  float q_prob;
  float estimate;
  float cap;
  unsigned int pos_and_flags;
};

struct Qwen4HybridTreeBuildParams {
  float temp;
  float top_p;
  float min_p;
  unsigned int sample_top_k;
  unsigned int selector_top_k;
  unsigned int greedy;
  unsigned int seed_lo;
  unsigned int seed_hi;
  unsigned int step_index;
  unsigned int tree_width;
  unsigned int max_depth;
  unsigned int max_rows;
  unsigned int draft_vocab_size;
  unsigned int suffix_len;
  unsigned int anchor;
  unsigned int base_pos;
  unsigned int base_kv_pos;
  unsigned int suffix_match_order;
  float calib_slope;
  float calib_intercepts[8];
  float min_branch_prob;
  float suffix_prior_weight;
  float suffix_prior_cap;
  unsigned int max_tree_depth;
  unsigned int suffix_emp_packed;
};

struct GdnTreeDeferredParams {
  unsigned int pending_count;
  unsigned int read_slot;
  unsigned int write_slot;
  unsigned int total_verify_rows;
};

#ifndef __METAL_VERSION__

static_assert(sizeof(SpecTreeRow) == 8, "SpecTreeRow must be 8 bytes");
static_assert(sizeof(HybridTreeBuildParams) == 232,
              "HybridTreeBuildParams must be 232 bytes");
static_assert(sizeof(Qwen4TreeNodeObs) == 16,
              "Qwen4TreeNodeObs must be 16 bytes");
static_assert(sizeof(Qwen4HybridTreeBuildParams) == 128,
              "Qwen4HybridTreeBuildParams must be 128 bytes");
static_assert(sizeof(GdnTreeDeferredParams) == 16,
              "GdnTreeDeferredParams must be 16 bytes");

} // namespace omlx::m5

#endif // !__METAL_VERSION__

#endif // OMLX_SPEC_TREE_SHARED_H
