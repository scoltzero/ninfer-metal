#pragma once

#include "omlx_m5/types.h"
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>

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

// Decode phase-timing ledger, enabled only by OMLX_M5_PHASE_TIMING=1 (one
// cached branch per site when unset). Per-request receipts are printed to
// stderr as `miv phase_receipt {json}` lines; process histograms are exported
// on /metrics as ninfer_metal_phase_us{phase=...}. Defined in
// native_backend.cpp.
namespace phase_timing {
[[nodiscard]] bool enabled() noexcept;
// Host clock in microseconds (mach_absolute_time base).
[[nodiscard]] double now_us() noexcept;
enum class BridgePhase : std::uint8_t { wait, handoff, detok, callback };
void record_bridge(BridgePhase phase, double us) noexcept;
// Host time of the most recent token emit from the decode thread (0 if none).
[[nodiscard]] double last_emit_us() noexcept;
[[nodiscard]] std::string prometheus_text();
} // namespace phase_timing

} // namespace omlx::m5
