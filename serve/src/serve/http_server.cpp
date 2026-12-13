#include "serve/http_server.h"

#include "miv_gateway.h"
#include "serve/c_bridge.h"

#include <stdexcept>
#include <utility>

namespace omlx::m5::serve {

struct ServeHttpServer::Impl {
  ServeConfig config;
  std::string host_addr;
  std::uint16_t configured_port = 0;
  std::string primary_model_id;
  MivGatewayContext *ctx = nullptr;
  MivGatewayServer *server = nullptr;

  Impl(ServeConfig cfg, std::shared_ptr<MultiModelHost> host,
       ProviderRegistry registry = {})
      : config(cfg),
        host_addr(cfg.host),
        configured_port(static_cast<std::uint16_t>(cfg.port)),
        primary_model_id(host != nullptr ? host->primary_model_id()
                                         : std::string{}) {
    ctx = miv_gateway_context_create_cpp(std::move(cfg), std::move(host),
                                         std::move(registry));
    server = miv_gateway_create(ctx);
    if (server == nullptr) {
      miv_gateway_context_destroy(ctx);
      ctx = nullptr;
      throw std::runtime_error("failed to create MivGatewayServer");
    }
  }

  ~Impl() {
    if (server != nullptr) {
      miv_gateway_destroy(server);
      server = nullptr;
    }
    if (ctx != nullptr) {
      miv_gateway_context_destroy(ctx);
      ctx = nullptr;
    }
  }
};

ServeHttpServer::ServeHttpServer(ServeConfig config,
                                 std::shared_ptr<EngineRouter> router,
                                 std::shared_ptr<Tokenizer> tokenizer,
                                 std::shared_ptr<ChatTemplate> chat_template) {
  auto host = std::make_shared<MultiModelHost>(
      resolve_total_memory_budget_bytes(config));
  ModelInstance inst;
  inst.id = resolve_model_id(config);
  inst.provider_id = router != nullptr ? router->provider_id() : "io.ninfer.metal";
  inst.backend_mode = router != nullptr ? router->backend_mode() : "inproc";
  inst.router = std::move(router);
  inst.tokenizer = std::move(tokenizer);
  inst.chat_template = std::move(chat_template);
  inst.max_context = config.max_context;
  inst.max_concurrency = config.max_concurrency;
  inst.max_output_tokens = config.max_output_tokens;
  inst.thinking_effort_budgets = config.thinking_effort_budgets;
  inst.lora_adapter = config.lora_adapter;
  inst.lora_mode = config.lora_mode;
  const auto loaded = to_load_options(config);
  inst.configured_ane_mode = effective_load_prefill_ane_mode(loaded);
  inst.configured_kv_accel_mode = loaded.kv_accel_mode;
  inst.configured_rope_scaling_mode = loaded.rope_scaling_mode;
  host->add_model(std::move(inst));
  impl_ = std::make_unique<Impl>(std::move(config), std::move(host));
}

ServeHttpServer::ServeHttpServer(ServeConfig config,
                                 std::shared_ptr<MultiModelHost> host,
                                 ProviderRegistry registry)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(host),
                                   std::move(registry))) {}

ServeHttpServer::~ServeHttpServer() { stop(); }

int ServeHttpServer::bind() {
  std::string bind_auth_err;
  if (!validate_bind_auth_safety(impl_->config, &bind_auth_err)) {
    throw std::runtime_error(bind_auth_err);
  }
  const int port = miv_gateway_bind(impl_->server, impl_->host_addr.c_str(),
                                    impl_->configured_port);
  if (port <= 0) {
    const char *err = miv_gateway_last_error(impl_->server);
    throw std::runtime_error(err != nullptr && *err != '\0'
                                 ? std::string(err)
                                 : "failed to bind HTTP server");
  }
  return port;
}

void ServeHttpServer::listen_after_bind() {
  if (miv_gateway_listen_after_bind(impl_->server) != 0) {
    const char *err = miv_gateway_last_error(impl_->server);
    throw std::runtime_error(err != nullptr && *err != '\0'
                                 ? std::string(err)
                                 : "gateway server listen_after_bind failed");
  }
}

void ServeHttpServer::stop() {
  if (impl_ != nullptr) {
    miv_gateway_stop(impl_->server);
    miv_bridge_stop_managed_aux(impl_->ctx);
  }
}

int ServeHttpServer::bound_port() const noexcept {
  const int port = impl_ != nullptr ? miv_gateway_port(impl_->server) : 0;
  return port > 0 ? port : -1;
}

const std::string &ServeHttpServer::model_id() const noexcept {
  return impl_->primary_model_id;
}

} // namespace omlx::m5::serve
