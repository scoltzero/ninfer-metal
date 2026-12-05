#pragma once

#include "omlx_m5/types.h"
#include <nlohmann/json.hpp>

namespace omlx::m5 {

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    DraftPositionStats, offered, reached, accepted, excluded_rounds)

// SPI v2 peers can omit fields added by a newer runtime.
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    RequestStats, prefix_restored_tokens, spec_rounds, ar_steps, decode_mode,
    fallback_reason, prefix_created_tokens, matched_checkpoint_kind, slot_id,
    prefill_tps, prefill_computed_tokens, draft_proposed, draft_accepted,
    draft_committed, draft_first_projected, draft_first_reused, max_verify_rows,
    packed_verify_rounds, grouped_verify_rounds, async_commits,
    speculative_wall_ms, draft_wall_ms, verify_wall_ms, selector_wall_ms,
    replay_wall_ms, draft_positions, first_draft_positions,
    thinking_draft_positions, prefix_payload_cpu_ms)

} // namespace omlx::m5
