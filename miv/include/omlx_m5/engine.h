#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "omlx_m5/types.h"

namespace omlx::m5 {

class Engine final {
public:
  static std::unique_ptr<Engine> create(const LoadOptions &load_options = {});
  static std::unique_ptr<Engine>
  create_fake(const LoadOptions &load_options = {},
              const FakeBackendOptions &fake_options = {});

  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;
  Engine(Engine &&) = delete;
  Engine &operator=(Engine &&) = delete;
  ~Engine();

  [[nodiscard]] std::uint64_t submit(SubmitRequest request);
  [[nodiscard]] bool cancel(std::uint64_t request_id);
  [[nodiscard]] bool stop_generation(std::uint64_t request_id);
  [[nodiscard]] std::vector<TokenEvent>
  poll_events(std::chrono::microseconds max_wait);
  [[nodiscard]] CapacityReport capacity() const;
  [[nodiscard]] StatsReport stats() const;
  [[nodiscard]] std::uint64_t resident_memory_bytes() const;
  [[nodiscard]] std::string gpu_fault_error() const;
  [[nodiscard]] TrimCacheReport trim_cache(std::uint64_t target_free_bytes = 0);
  [[nodiscard]] TrimCacheReport clear_hot_cache(bool include_pinned = true);
  [[nodiscard]] TrimCacheReport clear_vision_cache();
  [[nodiscard]] KvCacheReapReport
  reap_kv_cache(const KvCacheReapRequest &request = {});
  [[nodiscard]] KvCacheReapReport clear_cold_cache(bool include_pinned = true);
  void set_scheduler_hint(const SchedulerHint &hint);
  [[nodiscard]] SlotControlReport
  shrink_idle_secondary_slots(std::uint64_t target_free_bytes = 0);
  [[nodiscard]] SlotControlReport
  expand_slots_to_budget(std::size_t target_slots = 0);
  [[nodiscard]] bool reload_lora(const std::string &lora_adapter,
                                 const std::string &lora_mode = "bypass",
                                 std::string *error = nullptr);
  void shutdown();

private:
  class Impl;

  explicit Engine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5
