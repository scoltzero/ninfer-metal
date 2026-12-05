#pragma once

#include "serve/config.h"
#include "serve/multi_model_host.h"
#include "serve/prompt_prep_cache.h"
#include "serve/responses_store.h"

#include <cpp-httplib/httplib.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace omlx::m5::serve {

struct OpenAIResponsesCallbacks {
  // Resolves the target model for the parsed request body; writes an HTTP error
  // to `res` and returns nullptr when no model matches.
  std::function<std::shared_ptr<ModelInstance>(const OrderedJson &body,
                                               httplib::Response &res)>
      resolve_model;

  // Optional: merges in-memory cached MCP tools (zero RPC) into OpenAI-format tools.
  std::function<void(OrderedJson &openai_tools)> merge_mcp_tools;

  // Optional: returns true if the peer has closed the HTTP connection.
  std::function<bool(const httplib::Request &req)> is_disconnected;

  // Optional: telemetry callback invoked when a client disconnects mid-request.
  std::function<void(bool is_stream)> on_client_disconnect;

  // Optional: classifies request QoS priority (Interactive / Normal / Background).
  std::function<RequestPriority(const ModelInstance &target,
                                const OrderedJson &body)>
      resolve_priority;
};

class OpenAIResponsesHandler final {
public:
  OpenAIResponsesHandler(const ServeConfig &config, MultiModelHost &host,
                         ResponsesStore &store,
                         PromptPreparationCache &prep_cache,
                         OpenAIResponsesCallbacks callbacks = {});

  // POST /v1/responses (and /responses, /v1/v1/responses)
  void handle_create(const httplib::Request &req, httplib::Response &res);

  // POST /v1/responses/input_tokens
  void handle_input_tokens(const httplib::Request &req, httplib::Response &res);

  // GET /v1/responses/{id}
  void handle_get(const httplib::Request &req, httplib::Response &res,
                  const std::string &response_id);

  // POST /v1/responses/{id}/cancel
  void handle_cancel(const httplib::Request &req, httplib::Response &res,
                     const std::string &response_id);

  // DELETE /v1/responses/{id}
  void handle_delete(const httplib::Request &req, httplib::Response &res,
                     const std::string &response_id);

  // GET /v1/responses/{id}/input_items
  void handle_input_items(const httplib::Request &req, httplib::Response &res,
                          const std::string &response_id);

private:
  struct InFlightEntry {
    std::weak_ptr<RequestStream> stream;
    std::int64_t created_at = 0;
    OrderedJson initial_envelope;
    std::vector<OrderedJson> input_items;
    bool store_enabled = true;
    std::string root_session_id;
    std::string explicit_thread_id;
    std::uint64_t session_id_hash = 0;
    SessionStreamRole stream_role = SessionStreamRole::MainInteractive;
    std::string model_id;
    std::uint64_t prefix_env_hash = 0;
    bool preserve_thinking = true;
    std::shared_ptr<std::atomic<bool>> api_cancelled;
  };

  const ServeConfig &config_;
  MultiModelHost &host_;
  ResponsesStore &store_;
  PromptPreparationCache &prep_cache_;
  OpenAIResponsesCallbacks callbacks_;
  mutable std::mutex in_flight_mutex_;
  std::unordered_map<std::string, InFlightEntry> in_flight_;
};

} // namespace omlx::m5::serve
