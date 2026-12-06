#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MivGatewayContext MivGatewayContext;
typedef struct MivGatewayServer MivGatewayServer;

// Creates a new gateway server wrapping an initialized MivGatewayContext.
// Does NOT take ownership of `ctx` (caller destroys `MivGatewayServer` before
// destroying `MivGatewayContext`).
MivGatewayServer *miv_gateway_create(MivGatewayContext *ctx);

// Binds the TCP listener to `host:port` (`port == 0` picks an ephemeral port).
// Returns the bound port (> 0) on success, or -1 on error (inspect via
// `miv_gateway_last_error`).
int miv_gateway_bind(MivGatewayServer *server, const char *host, uint16_t port);

// Blocks the calling thread serving HTTP/SSE requests until `miv_gateway_stop`
// is called. Returns 0 on clean shutdown, or -1 on error.
int miv_gateway_listen_after_bind(MivGatewayServer *server);

// Thread-safe, idempotent stop trigger. May be called before, during, or after
// `miv_gateway_listen_after_bind`.
void miv_gateway_stop(MivGatewayServer *server);

// Returns the currently bound TCP port, or 0 if not bound.
int miv_gateway_port(const MivGatewayServer *server);

// Returns the last error message on `server` as a NUL-terminated UTF-8 string,
// or "" if no error occurred. Valid until the next call on `server` or destroy.
const char *miv_gateway_last_error(const MivGatewayServer *server);

// Stops (if still running) and frees `server`.
void miv_gateway_destroy(MivGatewayServer *server);

#ifdef __cplusplus
} // extern "C"
#endif
