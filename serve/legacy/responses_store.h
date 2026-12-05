#pragma once

#include "omlx_m5/types.h"
#include "serve/chat_template.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace omlx::m5::serve {

struct ResponseContextNode {
  std::shared_ptr<const ResponseContextNode> parent;
  std::vector<OrderedJson> turn_messages; // Incremental input messages + closed assistant message
  std::size_t owned_bytes = 0;
  std::size_t cumulative_bytes = 0;
  std::size_t cumulative_messages = 0;
};

struct StoredResponseRecord {
  std::string id;                    // "resp_<32hex>"
  std::string root_session_id;       // Stable session ID across previous_response_id chain
  std::string explicit_thread_id;    // Explicit per-thread ID (if supplied) for same-thread turn preemption
  std::uint64_t session_id_hash = 0; // Inherited across previous_response_id continuations
  SessionStreamRole stream_role = SessionStreamRole::MainInteractive;
  std::string model_id;
  std::uint64_t prefix_env_hash = 0; // Hash(model_id, instructions, ordered_tools, thinking_header)
  bool preserve_thinking = true;

  OrderedJson response_body;                      // Returned directly by GET /v1/responses/{id}
  std::vector<OrderedJson> input_items;           // Paginated by GET /v1/responses/{id}/input_items
  std::shared_ptr<const ResponseContextNode> context_dag;

  // Full committed token IDs including closed assistant turn (<|im_end|>\n) for O(delta) continuation.
  std::shared_ptr<const std::vector<std::int32_t>> committed_turn_tokens;
  std::vector<PrefixCheckpointTarget> base_checkpoints;
  std::chrono::steady_clock::time_point created_at =
      std::chrono::steady_clock::now();
};

// Approximate in-memory byte size of an OrderedJson value (for LRU byte budgeting).
[[nodiscard]] std::size_t
estimate_ordered_json_bytes(const OrderedJson &value) noexcept;

// Create an immutable parent-linked context DAG node with precomputed byte & message counts.
[[nodiscard]] std::shared_ptr<const ResponseContextNode>
make_response_context_node(std::shared_ptr<const ResponseContextNode> parent,
                           std::vector<OrderedJson> turn_messages);

// Materialize the full ordered message history from root to `leaf` iteratively (no recursion).
[[nodiscard]] std::vector<OrderedJson>
materialize_messages(const ResponseContextNode *leaf);

class ResponsesStore {
public:
  explicit ResponsesStore(
      std::size_t max_records = 2048,
      std::size_t max_bytes = 512ULL * 1024ULL * 1024ULL);

  [[nodiscard]] std::shared_ptr<const StoredResponseRecord>
  get(const std::string &id);
  void put(StoredResponseRecord record);
  bool erase(const std::string &id);
  void clear();

  [[nodiscard]] std::size_t size() const;
  [[nodiscard]] std::size_t bytes() const;

  [[nodiscard]] static std::vector<OrderedJson>
  materialize_messages(const ResponseContextNode *leaf) {
    return omlx::m5::serve::materialize_messages(leaf);
  }

private:
  struct Entry {
    std::string id;
    std::shared_ptr<const StoredResponseRecord> record;
    std::size_t owned_bytes = 0;
  };

  static std::size_t estimate_record_bytes(const StoredResponseRecord &record) noexcept;
  void evict_locked() noexcept;

  std::size_t max_records_ = 2048;
  std::size_t max_bytes_ = 512ULL * 1024ULL * 1024ULL;
  mutable std::mutex mutex_;
  std::list<Entry> lru_;
  std::unordered_map<std::string, std::list<Entry>::iterator> index_;
  std::size_t total_bytes_ = 0;
};

} // namespace omlx::m5::serve
