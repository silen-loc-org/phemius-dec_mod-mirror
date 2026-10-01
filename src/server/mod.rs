use std::sync::{Arc, Mutex};

use actix_web::{App, HttpResponse, HttpServer, Responder, web};

use crate::{
    decisions::{self, AppState, DecisionForm, DecisionRequest, ErrorResponse},
    laya::LayaWorker,
    ui,
};

async fn index() -> impl Responder {
    HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(ui::page().into_string())
}

async fn stylesheet() -> impl Responder {
    HttpResponse::Ok()
        .content_type("text/css; charset=utf-8")
        .body(ui::CSS)
}

async fn htmx() -> impl Responder {
    HttpResponse::Ok()
        .content_type("text/javascript; charset=utf-8")
        .body(ui::HTMX)
}

async fn decide_from_form(
    state: web::Data<AppState>,
    form: web::Form<DecisionForm>,
) -> impl Responder {
    let request = DecisionRequest {
        input: form.input.clone(),
        decision: form.decision.clone(),
        options: form
            .options
            .split(',')
            .map(str::trim)
            .filter(|option| !option.is_empty())
            .map(str::to_owned)
            .collect(),
    };

    let result = match decisions::make_decision(&state, request).await {
        Ok(result) => ui::result_markup(&result),
        Err(error) => ui::error_markup(&error),
    };

    HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(result.into_string())
}

async fn health(state: web::Data<AppState>) -> impl Responder {
    HttpResponse::Ok().json(serde_json::json!({
        "status": "ok",
        "local": true,
        "engine": if state.laya.is_some() { "laya" } else { "unavailable" }
    }))
}

async fn decide(state: web::Data<AppState>, request: web::Json<DecisionRequest>) -> HttpResponse {
    match decisions::make_decision(&state, request.into_inner()).await {
        Ok(result) => HttpResponse::Ok().json(result),
        Err(error) => HttpResponse::BadRequest().json(ErrorResponse { error }),
    }
}

pub(crate) async fn run() -> std::io::Result<()> {
    let address = "127.0.0.1:8080";
    let (worker_path, model_path) = crate::laya::install_bundle()?;
    eprintln!("Starting embedded local Laya model (offline mode)");
    let laya = Some(Arc::new(Mutex::new(LayaWorker::start(
        &worker_path,
        &model_path,
    )?)));
    let state = web::Data::new(AppState { laya });
    println!("Local Decisions is running at http://{address}");
    HttpServer::new(move || {
        App::new()
            .app_data(state.clone())
            .route("/", web::get().to(index))
            .route("/app.css", web::get().to(stylesheet))
            .route("/htmx.min.js", web::get().to(htmx))
            .route("/health", web::get().to(health))
            .route("/decide/ui", web::post().to(decide_from_form))
            .route("/v1/decide", web::post().to(decide))
    })
    .bind(address)?
    .run()
    .await
}
