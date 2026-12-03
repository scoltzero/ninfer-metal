#include "serve/responses_store.h"

#include <algorithm>
#include <utility>

namespace omlx::m5::serve {

std::size_t estimate_ordered_json_bytes(const OrderedJson &value) noexcept {
  constexpr std::size_t kNodeOverhead = sizeof(OrderedJson);
  if (value.is_string()) {
    return kNodeOverhead + value.get_ref<const std::string &>().size();
  }
  if (value.is_array()) {
    std::size_t total = kNodeOverhead;
    for (const auto &elem : value) {
      total += estimate_ordered_json_bytes(elem);
    }
    return total;
  }
  if (value.is_object()) {
    std::size_t total = kNodeOverhead;
    for (const auto &item : value.items()) {
      total += item.key().size() + sizeof(std::string) +
               estimate_ordered_json_bytes(item.value());
    }
    return total;
  }
  return kNodeOverhead;
}

std::shared_ptr<const ResponseContextNode>
make_response_context_node(std::shared_ptr<const ResponseContextNode> parent,
                           std::vector<OrderedJson> turn_messages) {
  auto node = std::make_shared<ResponseContextNode>();
  std::size_t owned = sizeof(ResponseContextNode);
  for (const auto &msg : turn_messages) {
    owned += estimate_ordered_json_bytes(msg);
  }
  node->owned_bytes = owned;
  node->cumulative_bytes =
      owned + (parent != nullptr ? parent->cumulative_bytes : 0U);
  node->cumulative_messages =
      turn_messages.size() +
      (parent != nullptr ? parent->cumulative_messages : 0U);
  node->parent = std::move(parent);
  node->turn_messages = std::move(turn_messages);
  return node;
}

std::vector<OrderedJson>
materialize_messages(const ResponseContextNode *leaf) {
  if (leaf == nullptr) {
    return {};
  }
  std::vector<const ResponseContextNode *> chain;
  for (const ResponseContextNode *cur = leaf; cur != nullptr;
       cur = cur->parent.get()) {
    chain.push_back(cur);
  }
  std::reverse(chain.begin(), chain.end());

  std::vector<OrderedJson> out;
  out.reserve(leaf->cumulative_messages);
  for (const ResponseContextNode *node : chain) {
    out.insert(out.end(), node->turn_messages.begin(),
               node->turn_messages.end());
  }
  return out;
}

ResponsesStore::ResponsesStore(std::size_t max_records, std::size_t max_bytes)
    : max_records_(max_records), max_bytes_(max_bytes) {}

std::size_t
ResponsesStore::estimate_record_bytes(const StoredResponseRecord &record) noexcept {
  std::size_t total = sizeof(StoredResponseRecord) + record.id.size() +
                      record.root_session_id.size() + record.model_id.size();
  total += estimate_ordered_json_bytes(record.response_body);
  for (const auto &item : record.input_items) {
    total += estimate_ordered_json_bytes(item);
  }
  // Account only for marginal owned bytes of the leaf DAG node because parent nodes
  // are shared via reference counting across the conversation chain.
  if (record.context_dag != nullptr) {
    if (record.context_dag->owned_bytes > 0U) {
      total += record.context_dag->owned_bytes;
    } else {
      total += sizeof(ResponseContextNode);
      for (const auto &msg : record.context_dag->turn_messages) {
        total += estimate_ordered_json_bytes(msg);
      }
    }
  }
  if (record.committed_turn_tokens != nullptr) {
    total += record.committed_turn_tokens->size() * sizeof(std::int32_t);
  }
  total += record.base_checkpoints.size() * sizeof(PrefixCheckpointTarget);
  return total;
}

std::shared_ptr<const StoredResponseRecord>
ResponsesStore::get(const std::string &id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = index_.find(id);
  if (it == index_.end()) {
    return nullptr;
  }
  lru_.splice(lru_.begin(), lru_, it->second);
  return it->second->record;
}

void ResponsesStore::put(StoredResponseRecord record) {
  if (record.id.empty() || max_records_ == 0U || max_bytes_ == 0U) {
    return;
  }
  if (record.created_at == std::chrono::steady_clock::time_point{}) {
    record.created_at = std::chrono::steady_clock::now();
  }
  const std::size_t rec_bytes = estimate_record_bytes(record);
  std::string key = record.id;
  auto shared = std::make_shared<const StoredResponseRecord>(std::move(record));

  std::lock_guard<std::mutex> lock(mutex_);
  if (const auto it = index_.find(key); it != index_.end()) {
    total_bytes_ = (total_bytes_ >= it->second->owned_bytes)
                       ? (total_bytes_ - it->second->owned_bytes)
                       : 0U;
    lru_.erase(it->second);
    index_.erase(it);
  }
  if (rec_bytes > max_bytes_) {
    return;
  }
  lru_.push_front(Entry{
      .id = key,
      .record = std::move(shared),
      .owned_bytes = rec_bytes,
  });
  index_[std::move(key)] = lru_.begin();
  total_bytes_ += rec_bytes;
  evict_locked();
}

bool ResponsesStore::erase(const std::string &id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = index_.find(id);
  if (it == index_.end()) {
    return false;
  }
  total_bytes_ = (total_bytes_ >= it->second->owned_bytes)
                     ? (total_bytes_ - it->second->owned_bytes)
                     : 0U;
  lru_.erase(it->second);
  index_.erase(it);
  return true;
}

void ResponsesStore::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  index_.clear();
  lru_.clear();
  total_bytes_ = 0;
}

std::size_t ResponsesStore::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return lru_.size();
}

std::size_t ResponsesStore::bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return total_bytes_;
}

void ResponsesStore::evict_locked() noexcept {
  while (!lru_.empty() &&
         (lru_.size() > max_records_ || total_bytes_ > max_bytes_)) {
    const auto &victim = lru_.back();
    total_bytes_ = (total_bytes_ >= victim.owned_bytes)
                       ? (total_bytes_ - victim.owned_bytes)
                       : 0U;
    index_.erase(victim.id);
    lru_.pop_back();
  }
}

} // namespace omlx::m5::serve
