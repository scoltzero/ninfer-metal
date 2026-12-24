//! `libmiv_gateway.a`: embeds smg (sgl-model-gateway) in-process and bridges it
//! to the MIV C++ engine via `serve/src/serve/c_bridge.h`.

mod aux_proxy;
mod compaction;
mod compat;
mod control_routes;
mod error_json;
mod ffi;
mod grammar;
mod inference;
mod keepalive;
mod middleware;
mod responses_store;
mod scheduler;
mod server;
mod tokenizer;

use std::ffi::{c_char, c_int, CStr};

use ffi::MivGatewayContext;
use server::MivGatewayServer;

#[no_mangle]
pub unsafe extern "C" fn miv_gateway_create(ctx: *mut MivGatewayContext) -> *mut MivGatewayServer {
    if ctx.is_null() {
        return std::ptr::null_mut();
    }
    let srv = Box::new(unsafe { MivGatewayServer::new(ctx) });
    Box::into_raw(srv)
}

#[no_mangle]
pub unsafe extern "C" fn miv_gateway_bind(
    server: *mut MivGatewayServer,
    host: *const c_char,
    port: u16,
) -> c_int {
    if server.is_null() {
        return -1;
    }
    let srv = unsafe { &*server };
    let host_str = if host.is_null() {
        "127.0.0.1"
    } else {
        match unsafe { CStr::from_ptr(host) }.to_str() {
            Ok(s) if !s.is_empty() => s,
            _ => {
                srv.set_error("invalid UTF-8 host string");
                return -1;
            }
        }
    };

    match srv.bind(host_str, port) {
        Ok(bound) => bound as c_int,
        Err(err) => {
            srv.set_error(err);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn miv_gateway_listen_after_bind(server: *mut MivGatewayServer) -> c_int {
    if server.is_null() {
        return -1;
    }
    let srv = unsafe { &*server };
    match srv.listen_after_bind() {
        Ok(()) => 0,
        Err(err) => {
            srv.set_error(err);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn miv_gateway_stop(server: *mut MivGatewayServer) {
    if !server.is_null() {
        let srv = unsafe { &*server };
        srv.stop();
    }
}

#[no_mangle]
pub unsafe extern "C" fn miv_gateway_port(server: *const MivGatewayServer) -> c_int {
    if server.is_null() {
        return 0;
    }
    let srv = unsafe { &*server };
    srv.port()
}

#[no_mangle]
pub unsafe extern "C" fn miv_gateway_last_error(server: *const MivGatewayServer) -> *const c_char {
    if server.is_null() {
        return c"null MivGatewayServer pointer".as_ptr();
    }
    let srv = unsafe { &*server };
    srv.last_error_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn miv_gateway_destroy(server: *mut MivGatewayServer) {
    if !server.is_null() {
        let srv = unsafe { Box::from_raw(server) };
        srv.stop();
        drop(srv);
    }
}
