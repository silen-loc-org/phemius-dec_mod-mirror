use std::sync::{Arc, Mutex};

use actix_web::{App, HttpResponse, HttpServer, Responder, web};

use crate::{
    decisions::{self, AppState, DecisionRequest, ErrorResponse},
    laya::LayaWorker,
};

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
    let port = std::env::var("PORT").unwrap_or_else(|_| "8080".to_owned());
    let address = format!("0.0.0.0:{port}");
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
            .route("/health", web::get().to(health))
            .route("/v1/decide", web::post().to(decide))
    })
    .bind(&address)?
    .run()
    .await
}
