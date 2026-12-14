pub mod chat;
pub mod metrics;
pub mod models;

use axum::extract::{DefaultBodyLimit, Request};
use axum::http::{header, HeaderValue};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use crate::state::AppState;

/// Only loopback web origins may call the API from a browser (the server has no auth).
/// Uses strict `url::Url` parsing to reject userinfo (`http://localhost:@evil.com`),
/// lookalike domains (`http://localhost.evil.com`), paths, queries, fragments, and non-HTTP schemes.
pub fn is_loopback_origin(origin: &HeaderValue) -> bool {
    let Ok(raw) = origin.to_str() else {
        return false;
    };
    let Ok(parsed) = url::Url::parse(raw) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    if parsed.path() != "/" || parsed.query().is_some() || parsed.fragment().is_some() {
        return false;
    }
    match parsed.host() {
        Some(url::Host::Domain(d)) => d.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip == std::net::Ipv4Addr::LOCALHOST,
        Some(url::Host::Ipv6(ip)) => ip == std::net::Ipv6Addr::LOCALHOST,
        None => false,
    }
}

async fn security_headers(req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::X_FRAME_OPTIONS,
        HeaderValue::from_static("DENY"),
    );
    resp
}

pub fn create_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin, _| is_loopback_origin(origin)))
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/health", get(metrics::health_check))
        .route("/report", get(metrics::report_handler))
        .route("/proof", get(metrics::proof_handler))
        .route("/proofs", get(metrics::proof_handler))
        .route("/metrics", get(metrics::metrics_handler))
        .route("/v1/models", get(models::list_models))
        .route("/props", get(models::props))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(chat::completions))
        .route("/v1/embeddings", post(chat::embeddings))
        .route("/infill", post(chat::infill))
        .route("/tokenize", post(chat::tokenize))
        .route("/apply-template", post(chat::apply_template))
        .layer(cors)
        .layer(middleware::from_fn(security_headers))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(o: &str) -> bool {
        is_loopback_origin(&HeaderValue::from_str(o).unwrap())
    }

    #[test]
    fn loopback_origins_accepted() {
        assert!(ok("http://localhost:3000"));
        assert!(ok("http://127.0.0.1:5173"));
        assert!(ok("https://localhost"));
        assert!(ok("http://[::1]:8090"));
    }

    #[test]
    fn lookalike_and_foreign_origins_rejected() {
        assert!(!ok("http://localhost.evil.com"));
        assert!(!ok("http://127.0.0.1.evil.com:80"));
        assert!(!ok("http://evil.com"));
        assert!(!ok("http://evil.com/localhost"));
        assert!(!ok("vscode-webview://abc"));
        assert!(!ok("null"));
        assert!(!ok("http://localhostx"));
        assert!(!ok("http://localhost:@evil.com"));
        assert!(!ok("http://user:pass@localhost:3000"));
        assert!(!ok("http://localhost:3000/evil"));
    }
}
