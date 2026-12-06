#pragma once

#include "omlx_m5/types.h"
#include "serve/byte_span.h"
#include "serve/chat_template.h"
#include "serve/request_intent.h"
#include "serve/tokenizer.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace omlx::m5::serve {

// Deterministic 64-bit hash over OrderedJson preserving object key order.
[[nodiscard]] std::uint64_t hash_ordered_json_64(const OrderedJson &value) noexcept;

struct PreparedPromptPlan {
  std::uint64_t full_request_hash = 0; // Hash of (model_id, tools, messages, template_kwargs)
  std::uint64_t system_tools_sig_hash = 0; // Deterministic hash of (leading system/dev, tools, suppress_thinking)
  std::uint64_t session_id_hash = 0;   // Stable session lineage hash
  std::string session_id;              // Explicit or derived session affinity ID
  std::shared_ptr<const std::vector<std::int32_t>> prompt_tokens;
  std::vector<PrefixCheckpointTarget> checkpoint_targets; // Strictly ascending & deduplicated
  std::size_t pregen_history_token_offset = 0; // Exact pre-generation history boundary (survives SharedPinned merge)
  bool prompt_opens_think = false;
};

struct IncrementalMessagePrefix {
  std::uint64_t prefix_key_hash = 0; // (model_id, tools_hash, kwargs_hash, messages[0..k)_hash)
  std::uint64_t prefix_key_hash_hi = 0;
  std::size_t message_count = 0;
  std::string last_message_role;
  std::string rendered_prefix_text; // Exact rendered prefix under add_generation_prompt = false
  std::vector<ByteSpan> literal_spans;
  std::vector<std::int32_t> prefix_tokens;
  std::vector<PrefixCheckpointTarget> prefix_checkpoints;
};

struct AssistantTurnTokenRecord {
  std::uint64_t assistant_msg_hash = 0;
  std::uint64_t assistant_msg_hash_hi = 0;
  std::vector<std::int32_t> exact_turn_tokens; // [<|im_start|>assistant\n...] + emitted + [<|im_end|>\n]
};

struct DeltaTurnEncodeResult {
  std::string delta_text;
  std::vector<ByteSpan> delta_literal_spans;
  std::vector<std::int32_t> delta_tokens;
  std::size_t delta_history_byte_end = 0;
  std::size_t delta_history_token_count = 0;
  std::vector<std::size_t> extra_boundary_token_offsets;
  bool prompt_opens_think = false;
};

class PromptPreparationCache {
public:
  explicit PromptPreparationCache(
      std::size_t l1_capacity = 64,
      std::chrono::seconds l1_ttl = std::chrono::seconds(60),
      std::size_t l2_capacity = 128,
      std::size_t l3_capacity = 256);

  // Reusable Synthetic User Anchor Stripping (__MIV_DELTA_ANCHOR__) helper shared by
  // L2 incremental prefix caching and /v1/responses O(delta) token-chain continuation.
  // Returns std::nullopt when delta rendering cannot preserve BPE/template invariance,
  // signaling the caller to fall back cleanly to full render_ordered + encode_with_boundaries.
  [[nodiscard]] static std::optional<DeltaTurnEncodeResult>
  try_render_and_encode_delta_turns(
      const ChatTemplate &tmpl,
      const Tokenizer &tok,
      std::string_view prev_last_role,
      const OrderedJson &delta_messages,
      const OrderedJson &template_kwargs,
      bool add_generation_prompt = true,
      std::span<const std::size_t> extra_delta_msg_indices = {},
      const std::function<bool()> &is_cancelled = {});

  [[nodiscard]] static std::uint64_t compute_system_tools_sig_hash(
      const OrderedJson &normalized_messages,
      const OrderedJson &normalized_tools,
      bool suppress_thinking) noexcept;

  [[nodiscard]] static std::pair<std::string, std::uint64_t>
  resolve_session_identity(
      std::string_view model_id,
      const OrderedJson &normalized_tools,
      const OrderedJson &normalized_messages,
      std::string explicit_session_id,
      std::uint64_t system_tools_sig_hash,
      RequestIntentKind intent_kind = RequestIntentKind::MainInteractive);

  [[nodiscard]] PreparedPromptPlan prepare_chat_prompt(
      std::string_view model_id,
      const ChatTemplate &tmpl,
      const Tokenizer &tok,
      const OrderedJson &normalized_messages,
      const OrderedJson &normalized_tools,
      const OrderedJson &template_kwargs,
      std::span<const std::size_t> explicit_cache_control_msg_indices,
      bool tools_pinned,
      bool system_pinned,
      std::string explicit_session_id,
      const std::function<bool()> &is_cancelled = {},
      RequestIntentKind intent_kind = RequestIntentKind::MainInteractive);

  void record_assistant_turn_tokens(
      const OrderedJson &assistant_message,
      std::vector<std::int32_t> exact_turn_tokens,
      std::string_view model_id = {});

  void clear();

  [[nodiscard]] std::uint64_t l1_hits() const noexcept {
    return l1_hits_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t l2_hits() const noexcept {
    return l2_hits_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t l3_hits() const noexcept {
    return l3_hits_.load(std::memory_order_relaxed);
  }

private:
  struct L1Key {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;
    bool operator==(const L1Key &) const noexcept = default;
  };

  struct L1KeyHash {
    std::size_t operator()(const L1Key &k) const noexcept {
      return static_cast<std::size_t>(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL));
    }
  };

  struct L1Entry {
    L1Key key;
    PreparedPromptPlan plan;
    std::chrono::steady_clock::time_point stored_at;
  };

  struct L2Entry {
    L1Key key;
    IncrementalMessagePrefix prefix;
  };

  struct L3Entry {
    L1Key key;
    L1Key canonical_key;
    AssistantTurnTokenRecord record;
  };

  std::size_t l1_capacity_ = 64;
  std::chrono::seconds l1_ttl_{60};
  std::size_t l2_capacity_ = 128;
  std::size_t l3_capacity_ = 256;

  mutable std::mutex mutex_;

  std::list<L1Entry> l1_lru_;
  std::unordered_map<L1Key, std::list<L1Entry>::iterator, L1KeyHash> l1_index_;

  std::list<L2Entry> l2_lru_;
  std::unordered_map<L1Key, std::list<L2Entry>::iterator, L1KeyHash> l2_index_;

  std::list<L3Entry> l3_lru_;
  std::unordered_map<L1Key, std::list<L3Entry>::iterator, L1KeyHash> l3_index_;
  std::unordered_map<L1Key, std::list<L3Entry>::iterator, L1KeyHash>
      l3_canonical_index_;

  std::atomic<std::uint64_t> l1_hits_{0};
  std::atomic<std::uint64_t> l2_hits_{0};
  std::atomic<std::uint64_t> l3_hits_{0};
};

} // namespace omlx::m5::serve
