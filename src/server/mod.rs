//! HTTP surface.
//!
//! The endpoints mirror the Python API, plus an unauthenticated health probe:
//!
//! | Method | Path | Python equivalent |
//! | --- | --- | --- |
//! | `POST` | `/v1/classify_text` | `model.classify_text(text, tasks, ...)` |
//! | `POST` | `/v1/batch_classify_text` | `model.batch_classify_text(texts, tasks, ...)` |
//! | `POST` | `/v1/extract` | `model.extract_json(text, structures, ...)` |
//! | `GET` | `/health` | — |

use actix_web::{App, HttpResponse, HttpServer, Responder, http::StatusCode, web};

use crate::config::Config;
use crate::decisions::{
    AppState, BatchClassifyRequest, ClassifyRequest, ErrorResponse, ExtractRequest,
};

async fn health(state: web::Data<AppState>) -> impl Responder {
    let _ = state;
    HttpResponse::Ok().json(serde_json::json!({
        "status": "ok",
        "local": true,
        "engine": "GLiNER2.5-Decide"
    }))
}

async fn classify(state: web::Data<AppState>, request: web::Json<ClassifyRequest>) -> HttpResponse {
    let request = request.into_inner();
    let state = state.clone();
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
    request: web::Json<BatchClassifyRequest>,
) -> HttpResponse {
    let request = request.into_inner();
    let state = state.clone();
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

async fn extract(state: web::Data<AppState>, request: web::Json<ExtractRequest>) -> HttpResponse {
    let request = request.into_inner();
    let state = state.clone();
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

/// Register every route, so tests can build the same app without a socket.
pub fn configure(config: &mut web::ServiceConfig) {
    config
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

    HttpServer::new(move || App::new().app_data(state.clone()).configure(configure))
        .bind(&address)?
        .run()
        .await
}
