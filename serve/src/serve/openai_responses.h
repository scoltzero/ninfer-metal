#pragma once

#include "serve/config.h"
#include "serve/multi_model_host.h"
#include "serve/prompt_prep_cache.h"
#include "serve/responses_store.h"

#include <cpp-httplib/httplib.h>

#include <functional>
#include <memory>
#include <string>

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

  // DELETE /v1/responses/{id}
  void handle_delete(const httplib::Request &req, httplib::Response &res,
                     const std::string &response_id);

  // GET /v1/responses/{id}/input_items
  void handle_input_items(const httplib::Request &req, httplib::Response &res,
                          const std::string &response_id);

private:
  const ServeConfig &config_;
  MultiModelHost &host_;
  ResponsesStore &store_;
  PromptPreparationCache &prep_cache_;
  OpenAIResponsesCallbacks callbacks_;
};

} // namespace omlx::m5::serve
