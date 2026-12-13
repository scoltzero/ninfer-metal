use std::{
    convert::Infallible,
    future::Future,
    net::SocketAddr,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use axum::{
    body::Body,
    http::{header, HeaderValue, Method, Request, StatusCode, Uri},
    response::Response,
};
use tower::{Layer, Service};

use crate::{error_json::openai_error_response, ffi::HttpReply, server::GatewayAppState};

/// Peer socket address of the accepted TCP connection (inserted per connection).
#[derive(Clone, Copy, Debug)]
pub struct PeerAddr(pub SocketAddr);

const CORS_ALLOW_METHODS: &str = "GET, POST, DELETE, OPTIONS";
const CORS_ALLOW_HEADERS: &str = concat!(
    "Authorization, Content-Type, Content-Encoding, x-api-key, ",
    "anthropic-version, anthropic-beta, anthropic-session-id, ",
    "x-claude-code-session-id, session_id, X-Session-Id, ",
    "conversation_id, X-Conversation-Id, x-codex-turn-metadata, ",
    "x-codex-parent-thread-id, x-openai-subagent, x-codex-guardian, ",
    "X-MIV-Admin-Token, X-MIV-Aux-Token, X-MIV-Priority"
);
const CORS_EXPOSE_HEADERS: &str = concat!(
    "X-MIV-Clamped-Max-Tokens, X-MIV-Clamped-Top-K, X-MIV-Media-Stripped, ",
    "X-MIV-Structured-Output-Mode, X-MIV-Slot-Id, X-MIV-Dashboard"
);

/// Maps legacy aliases (`/v1/v1*`, `/messages*`, `/responses*`, `/tokenize`, `/detokenize`)
/// onto canonical paths.
pub fn rewrite_legacy_alias_path(path: &str) -> Option<String> {
    if path == "/v1/v1" {
        return Some("/v1".to_string());
    }
    if let Some(rest) = path.strip_prefix("/v1/v1/") {
        return Some(format!("/v1/{rest}"));
    }
    if path == "/tokenize" {
        return Some("/v1/tokenize".to_string());
    }
    if path == "/detokenize" {
        return Some("/v1/detokenize".to_string());
    }
    if path == "/rerank" {
        return Some("/v1/rerank".to_string());
    }
    for base in ["/messages", "/responses"] {
        if path == base || path.strip_prefix(base).is_some_and(|r| r.starts_with('/')) {
            return Some(format!("/v1{path}"));
        }
    }
    None
}

fn rewrite_uri(uri: &Uri, new_path: &str) -> Option<Uri> {
    let pq = match uri.query() {
        Some(q) if !q.is_empty() => format!("{new_path}?{q}"),
        _ => new_path.to_string(),
    };
    let mut parts = uri.clone().into_parts();
    parts.path_and_query = pq.parse().ok();
    Uri::from_parts(parts).ok()
}

pub fn apply_cors_headers(resp: &mut Response<Body>) {
    let h = resp.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    h.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static(CORS_ALLOW_METHODS),
    );
    h.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(CORS_ALLOW_HEADERS),
    );
    h.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static(CORS_EXPOSE_HEADERS),
    );
}

pub fn reply_to_response(reply: HttpReply) -> Response<Body> {
    let mut b = Response::builder()
        .status(StatusCode::from_u16(reply.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR));
    if !reply.content_type.is_empty() {
        b = b.header(header::CONTENT_TYPE, reply.content_type);
    }
    for (k, v) in reply.headers {
        b = b.header(k, v);
    }
    b.body(Body::from(reply.body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

/// Outermost MIV layer: CORS preflight, legacy alias rewrite, MIV auth policy,
/// CORS response headers, and the MIV access log.
#[derive(Clone)]
pub struct MivPreRoutingLayer {
    pub state: Arc<GatewayAppState>,
}

impl<S> Layer<S> for MivPreRoutingLayer {
    type Service = MivPreRoutingService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        MivPreRoutingService {
            inner,
            state: self.state.clone(),
        }
    }
}

#[derive(Clone)]
pub struct MivPreRoutingService<S> {
    inner: S,
    state: Arc<GatewayAppState>,
}

impl<S> Service<Request<Body>> for MivPreRoutingService<S>
where
    S: Service<Request<Body>, Response = Response<Body>, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Body>, Infallible>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: Request<Body>) -> Self::Future {
        let state = self.state.clone();
        let cors = state.cors;

        if req.method() == Method::OPTIONS {
            let mut resp = Response::builder()
                .status(StatusCode::NO_CONTENT)
                .body(Body::empty())
                .unwrap_or_else(|_| Response::new(Body::empty()));
            if cors {
                apply_cors_headers(&mut resp);
            }
            return Box::pin(async move { Ok(resp) });
        }

        if let Some(path) = rewrite_legacy_alias_path(req.uri().path()) {
            if let Some(uri) = rewrite_uri(req.uri(), &path) {
                *req.uri_mut() = uri;
            }
        }
        let path = req.uri().path().to_string();
        let remote = req
            .extensions()
            .get::<PeerAddr>()
            .map(|p| p.0.ip().to_string())
            .unwrap_or_default();

        if let Some(denied) =
            state
                .bridge
                .check_auth(req.method().as_str(), &path, req.headers(), &remote)
        {
            let mut resp = reply_to_response(denied);
            if cors {
                apply_cors_headers(&mut resp);
            }
            state.bridge.log_http_access(&path, resp.status().as_u16());
            return Box::pin(async move { Ok(resp) });
        }

        // Standard tower pattern: take the readied service, leave a clone behind.
        let clone = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, clone);
        Box::pin(async move {
            let mut resp = inner.call(req).await?;
            let st = resp.status();
            if (st == StatusCode::NOT_FOUND || st == StatusCode::METHOD_NOT_ALLOWED)
                && !resp.headers().contains_key(header::CONTENT_TYPE)
            {
                resp = if st == StatusCode::NOT_FOUND {
                    openai_error_response(st, "Endpoint not found", "invalid_request_error", Some("not_found"), None)
                } else {
                    openai_error_response(st, "Method not allowed", "invalid_request_error", Some("method_not_allowed"), None)
                };
            }
            if cors {
                apply_cors_headers(&mut resp);
            }
            state.bridge.log_http_access(&path, resp.status().as_u16());
            Ok(resp)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_legacy_paths_including_v1_v1_and_tokenize() {
        assert_eq!(rewrite_legacy_alias_path("/v1/v1").as_deref(), Some("/v1"));
        assert_eq!(
            rewrite_legacy_alias_path("/v1/v1/models").as_deref(),
            Some("/v1/models")
        );
        assert_eq!(
            rewrite_legacy_alias_path("/tokenize").as_deref(),
            Some("/v1/tokenize")
        );
        assert_eq!(
            rewrite_legacy_alias_path("/detokenize").as_deref(),
            Some("/v1/detokenize")
        );
        assert_eq!(
            rewrite_legacy_alias_path("/rerank").as_deref(),
            Some("/v1/rerank")
        );
        assert_eq!(
            rewrite_legacy_alias_path("/messages").as_deref(),
            Some("/v1/messages")
        );
        assert_eq!(
            rewrite_legacy_alias_path("/responses/resp_1").as_deref(),
            Some("/v1/responses/resp_1")
        );
        assert!(rewrite_legacy_alias_path("/v1/chat/completions").is_none());
    }
}
