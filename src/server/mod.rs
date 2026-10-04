//! HTTP surface.
//!
//! The endpoints mirror the Python API, plus the extras a local service wants:
//!
//! | Method | Path | Python equivalent |
//! | --- | --- | --- |
//! | `GET` | `/` | — (playground page, key embedded) |
//! | `POST` | `/v1/classify_text` | `model.classify_text(text, tasks, ...)` |
//! | `POST` | `/v1/batch_classify_text` | `model.batch_classify_text(texts, tasks, ...)` |
//! | `POST` | `/v1/extract` | `model.extract_json(text, structures, ...)` |
//! | `GET` | `/health` | — |
//!
//! The `/v1` POST routes check `X-Api-Key` (or `Authorization: Bearer <key>`)
//! against `API_KEY` when that variable is set; `GET /` and `GET /health` stay
//! public. Without `API_KEY` everything is open, which is the default local
//! mode.

use actix_web::{
    App, FromRequest, HttpRequest, HttpResponse, HttpServer, Responder, dev::Payload,
    http::StatusCode, http::header, web,
};

use crate::config::Config;
use crate::decisions::{
    AppState, BatchClassifyRequest, ClassifyRequest, ErrorResponse, ExtractRequest,
};

mod playground;

/// Port the playground page calls itself on when none is handed in.
///
/// [`run`] passes the configured port; the default keeps [`configure`] usable
/// from tests that only exercise auth or shapes.
const DEFAULT_PLAYGROUND_PORT: u16 = 8080;

/// The API key the `/v1` routes demand, from `API_KEY`.
struct ApiKey(Option<String>);

/// The playground page, rendered once at startup and served from memory.
struct Playground {
    html: std::sync::Arc<String>,
}

async fn health(state: web::Data<AppState>) -> impl Responder {
    let _ = state;
    HttpResponse::Ok().json(serde_json::json!({
        "status": "ok",
        "local": true,
        "engine": "GLiNER2.5-Decide"
    }))
}

async fn playground(page: web::Data<Playground>) -> impl Responder {
    let html = page.html.clone();
    HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(html.as_str().to_owned())
}

/// Proof that a request carried the configured API key.
///
/// An extractor ordered before the JSON body: when `API_KEY` is set and neither
/// header matches, extraction fails with `401` before the payload is read.
/// `X-Api-Key` is the header the playground sets; `Authorization: Bearer` is
/// accepted for clients that speak the standard header.
struct Authorized;

impl FromRequest for Authorized {
    type Error = actix_web::Error;
    type Future = std::future::Ready<Result<Self, Self::Error>>;

    fn from_request(request: &HttpRequest, _payload: &mut Payload) -> Self::Future {
        let expected = request
            .app_data::<web::Data<ApiKey>>()
            .and_then(|key| key.0.as_deref());
        let result = match expected {
            // No key configured: the endpoint is open.
            None => Ok(Self),
            Some(expected) => sent_key(request)
                .filter(|key| constant_time_eq(key, expected))
                .map_or_else(|| Err(unauthorized()), |_| Ok(Self)),
        };
        std::future::ready(result)
    }
}

/// Header name for `X-Api-Key`, the one the playground sets.
///
/// `actix-http` re-exports only the standard names, so this one is parsed from
/// its wire form; the parse cannot fail for a valid lowercase name.
fn x_api_key() -> header::HeaderName {
    static NAME: std::sync::OnceLock<header::HeaderName> = std::sync::OnceLock::new();
    NAME.get_or_init(|| {
        header::HeaderName::from_lowercase(b"x-api-key").expect("x-api-key is a valid header name")
    })
    .clone()
}

/// The key a request presents, from either accepted header.
fn sent_key(request: &HttpRequest) -> Option<&str> {
    let text_of = |name: &header::HeaderName| {
        request
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
    };
    text_of(&x_api_key())
        .or_else(|| {
            text_of(&header::AUTHORIZATION)
                .and_then(|value| value.strip_prefix("Bearer "))
                .map(str::trim)
        })
        .filter(|key| !key.is_empty())
}

/// The `401` an unmatched key gets, shaped like every other error answer.
fn unauthorized() -> actix_web::Error {
    actix_web::error::InternalError::from_response(
        "unauthorized",
        HttpResponse::Unauthorized().json(ErrorResponse {
            error: "missing or invalid API key".to_owned(),
        }),
    )
    .into()
}

/// Compare two strings without short-circuiting on the first mismatch byte.
fn constant_time_eq(left: &str, right: &str) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut diff = 0u8;
    for (a, b) in left.bytes().zip(right.bytes()) {
        diff |= a ^ b;
    }
    diff == 0
}

async fn classify(
    state: web::Data<AppState>,
    _api_key: Authorized,
    payload: web::Json<ClassifyRequest>,
) -> HttpResponse {
    let request = payload.into_inner();
    let result = web::block(move || {
        crate::decisions::classify(
            &state,
            &request.text,
            &request.tasks,
            request.include_confidence,
            request.max_len,
        )
    })
    .await;

    respond(result)
}

async fn batch_classify(
    state: web::Data<AppState>,
    _api_key: Authorized,
    payload: web::Json<BatchClassifyRequest>,
) -> HttpResponse {
    let request = payload.into_inner();
    let result = web::block(move || {
        crate::decisions::batch_classify(
            &state,
            &request.texts,
            &request.tasks,
            request.include_confidence,
            request.max_len,
        )
    })
    .await;

    respond(result)
}

async fn extract(
    state: web::Data<AppState>,
    _api_key: Authorized,
    payload: web::Json<ExtractRequest>,
) -> HttpResponse {
    let request = payload.into_inner();
    let result =
        web::block(move || crate::decisions::extract(&state, &request.text, &request)).await;

    respond(result)
}

fn respond<T: serde::Serialize>(
    result: Result<Result<T, String>, actix_web::error::BlockingError>,
) -> HttpResponse {
    match result {
        Ok(Ok(value)) => HttpResponse::Ok().json(value),
        Ok(Err(error)) => {
            log::warn!("request rejected: {error}");
            HttpResponse::BadRequest().json(ErrorResponse { error })
        }
        Err(error) => {
            log::error!("inference task failed: {error}");
            HttpResponse::build(StatusCode::INTERNAL_SERVER_ERROR).json(ErrorResponse {
                error: "inference failed".to_owned(),
            })
        }
    }
}

/// Register every route, so integration tests can build the same app without a
/// socket.
///
/// `api_key` turns the `/v1` POST routes into `X-Api-Key` (or `Authorization:
/// Bearer`) authenticated endpoints; `None` leaves them open, which is how a
/// keyless local run behaves. The `/` playground carries the key itself, so it
/// stays public either way.
pub fn configure(config: &mut web::ServiceConfig, api_key: Option<&str>) {
    configure_with(config, api_key, DEFAULT_PLAYGROUND_PORT);
}

/// The same, with the port the playground page should call itself on.
fn configure_with(config: &mut web::ServiceConfig, api_key: Option<&str>, port: u16) {
    config
        .app_data(web::Data::new(ApiKey(api_key.map(str::to_owned))))
        .app_data(web::Data::new(Playground {
            html: std::sync::Arc::new(playground::page(
                api_key.unwrap_or(""),
                &format!("http://127.0.0.1:{port}"),
            )),
        }))
        .route("/", web::get().to(playground))
        .route("/health", web::get().to(health))
        .route("/v1/classify_text", web::post().to(classify))
        .route("/v1/batch_classify_text", web::post().to(batch_classify))
        .route("/v1/extract", web::post().to(extract));
}

/// Bind `PORT` and serve until the process is asked to stop.
///
/// # Errors
/// Returns the io error from binding or from the server loop.
pub async fn run(config: &Config, engine: crate::engine::Engine) -> std::io::Result<()> {
    let state = web::Data::new(AppState {
        engine: std::sync::Arc::new(engine),
        gate: std::sync::Mutex::new(()),
    });
    let address = format!("0.0.0.0:{}", config.port);
    log::info!(
        "serving {} (storage {})",
        config.model_label(),
        config.storage_dir.display()
    );
    log::info!(
        "playground at http://127.0.0.1:{} ({})",
        config.port,
        if config.api_key.is_some() {
            "API key required on /v1"
        } else {
            "no API_KEY set, /v1 is open"
        }
    );

    let port = config.port;
    let api_key = config.api_key.clone();
    HttpServer::new(move || {
        App::new()
            .app_data(state.clone())
            .configure(|app| configure_with(app, api_key.as_deref(), port))
    })
    .bind(&address)?
    .run()
    .await
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, OnceLock};

    use actix_web::{http::StatusCode, web};

    use super::{configure_with, constant_time_eq};
    use crate::decisions::AppState;
    use crate::engine::Engine;

    /// The engine is only dereferenced after the JSON extractor succeeds, and
    /// every test here sends malformed JSON or a `GET`, so a state built
    /// without a checkpoint is enough — the model is never touched.
    fn state() -> web::Data<AppState> {
        web::Data::new(AppState {
            engine: engine(),
            gate: std::sync::Mutex::new(()),
        })
    }

    /// An engine without a checkpoint, for tests that never reach inference.
    static ENGINE: OnceLock<Arc<Engine>> = OnceLock::new();

    fn engine() -> Arc<Engine> {
        ENGINE.get_or_init(|| Arc::new(Engine::for_tests())).clone()
    }

    /// Build the test app. `init_service` returns an unnameable service type,
    /// so the build expands inline through a macro.
    macro_rules! app {
        ($key:expr) => {{
            actix_web::test::init_service(
                actix_web::App::new()
                    .app_data(state())
                    .configure(|config| configure_with(config, $key, 8123)),
            )
            .await
        }};
    }

    #[test]
    fn key_comparison_is_length_safe() {
        assert!(constant_time_eq("abc", "abc"));
        assert!(!constant_time_eq("abc", "abd"));
        assert!(!constant_time_eq("abc", "abcd"));
        assert!(!constant_time_eq("", "abc"));
    }

    #[actix_web::test]
    async fn wrong_key_is_401() {
        let app = app!(Some("secret"));
        let request = actix_web::test::TestRequest::post()
            .uri("/v1/classify_text")
            .insert_header(("content-type", "application/json"))
            .insert_header(("X-Api-Key", "wrong"))
            .set_payload("not json")
            .to_request();
        let response = actix_web::test::call_service(&app, request).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[actix_web::test]
    async fn no_key_is_401_when_one_is_configured() {
        let app = app!(Some("secret"));
        let request = actix_web::test::TestRequest::post()
            .uri("/v1/classify_text")
            .insert_header(("content-type", "application/json"))
            .set_payload("not json")
            .to_request();
        let response = actix_web::test::call_service(&app, request).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[actix_web::test]
    async fn right_key_gets_past_auth() {
        let app = app!(Some("secret"));
        // Auth lets it through; the JSON extractor then answers 400.
        let request = actix_web::test::TestRequest::post()
            .uri("/v1/classify_text")
            .insert_header(("content-type", "application/json"))
            .insert_header(("X-Api-Key", "secret"))
            .set_payload("not json")
            .to_request();
        let response = actix_web::test::call_service(&app, request).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[actix_web::test]
    async fn v1_is_open_without_a_configured_key() {
        let app = app!(None);
        let request = actix_web::test::TestRequest::post()
            .uri("/v1/classify_text")
            .insert_header(("content-type", "application/json"))
            .set_payload("not json")
            .to_request();
        let response = actix_web::test::call_service(&app, request).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[actix_web::test]
    async fn playground_and_health_are_public() {
        let app = app!(Some("secret"));
        for uri in ["/", "/health"] {
            let request = actix_web::test::TestRequest::get().uri(uri).to_request();
            let response = actix_web::test::call_service(&app, request).await;
            assert!(response.status().is_success(), "{uri}");
        }
    }

    #[actix_web::test]
    async fn playground_embeds_the_real_key_and_origin() {
        let app = app!(Some("s3cret"));
        let request = actix_web::test::TestRequest::get().uri("/").to_request();
        let response = actix_web::test::call_service(&app, request).await;
        let body = actix_web::test::read_body(response).await;
        let html = String::from_utf8(body.to_vec()).expect("utf-8");
        assert!(html.contains(r#""s3cret""#), "key missing: {html}");
        assert!(html.contains("http://127.0.0.1:8123"), "origin: {html}");
        assert!(html.contains("/v1/classify_text"), "endpoint: {html}");
    }
}
