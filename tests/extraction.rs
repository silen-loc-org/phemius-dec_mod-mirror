//! Extraction against the real checkpoint.
//!
//! `POST /v1/extract` is the port of `model.extract_json`: text plus a list of
//! properties comes back as a property → value object. These tests need a
//! checkpoint and skip without one.

use std::sync::{Arc, OnceLock};

use local_decisions::config::Config;
use local_decisions::decisions::{self, AppState, ExtractRequest};
use local_decisions::engine::Engine;
use local_decisions::server;
use serde_json::{Value, json};

static ENGINE: OnceLock<Option<Arc<Engine>>> = OnceLock::new();

fn checkpoint_available(config: &Config) -> bool {
    let required = [
        "config.json",
        "encoder_config/config.json",
        "tokenizer.json",
        "model.safetensors",
    ];
    required
        .iter()
        .all(|file| std::fs::metadata(config.model_dir.join(file)).is_ok_and(|meta| meta.len() > 0))
}

fn engine() -> Option<Arc<Engine>> {
    ENGINE
        .get_or_init(|| {
            let config = Config::from_env().expect("configuration");
            if !checkpoint_available(&config) {
                eprintln!("skipping: no checkpoint in {}", config.model_dir.display());
                return None;
            }
            match actix_web::rt::System::new().block_on(Engine::load(&config)) {
                Ok(engine) => Some(Arc::new(engine)),
                Err(error) => panic!("cannot load the model: {error}"),
            }
        })
        .clone()
}

async fn engine_async() -> Option<Arc<Engine>> {
    if let Some(loaded) = ENGINE.get() {
        return loaded.clone();
    }
    let config = Config::from_env().expect("configuration");
    if !checkpoint_available(&config) {
        return None;
    }
    let loaded = Some(Arc::new(Engine::load(&config).await.expect("engine")));
    let _ = ENGINE.set(loaded.clone());
    loaded
}

fn state(engine: Arc<Engine>) -> AppState {
    AppState {
        engine,
        gate: std::sync::Mutex::new(()),
    }
}

fn extract(state: &AppState, body: Value) -> Value {
    let request: ExtractRequest = serde_json::from_value(body).expect("request");
    decisions::extract(state, &request.text, &request).expect("extraction")
}

#[test]
fn properties_become_values() {
    let Some(engine) = engine() else { return };
    let state = state(engine);

    let answer = extract(
        &state,
        json!({
            "text": "the tool costs 2000 and you need to pay taxes of 210",
            "properties": ["taxes", "costs"]
        }),
    );

    // Every property comes back, as text, or null when the model finds nothing.
    assert!(answer.is_object(), "{answer}");
    let object = answer.as_object().expect("object");
    assert_eq!(object.len(), 2, "{answer}");
    assert!(
        object.contains_key("taxes") && object.contains_key("costs"),
        "{answer}"
    );
    for value in object.values() {
        assert!(value.is_string() || value.is_null(), "{answer}");
    }
}

#[test]
fn confidences_and_offsets_are_opt_in() {
    let Some(engine) = engine() else { return };
    let state = state(engine);
    let answer = extract(
        &state,
        json!({
            "text": "Berlin is the capital of Germany.",
            "properties": ["country"],
            "include_confidence": true,
            "include_spans": true
        }),
    );
    let value = &answer["country"];
    if value.is_null() {
        return;
    }
    let confidence = value["confidence"].as_f64().expect("confidence");
    let start = value["start"].as_u64().expect("start");
    let end = value["end"].as_u64().expect("end");
    assert!((0.0..=1.0).contains(&confidence), "{answer}");
    assert!(start < end, "{answer}");
}

#[test]
fn list_fields_collect_every_span() {
    let Some(engine) = engine() else { return };
    let state = state(engine);
    let answer = extract(
        &state,
        json!({
            "text": "Acme Corp hired Dana Reed as the new CTO in Berlin.",
            "properties": [{ "name": "company", "dtype": "list" }],
            "threshold": 0.3
        }),
    );
    assert!(answer["company"].is_array(), "{answer}");
}

#[test]
fn structures_are_answered_by_name() {
    let Some(engine) = engine() else { return };
    let state = state(engine);
    let answer = extract(
        &state,
        json!({
            "text": "Invoice 1842 was paid on 4 May 2026.",
            "structures": { "invoice": ["number", "date"] }
        }),
    );
    let instances = answer["invoice"].as_array().expect("array of instances");
    if let Some(first) = instances.first() {
        assert!(first.is_object(), "{first}");
    }
}

#[test]
fn malformed_extraction_requests_are_rejected() {
    let Some(engine) = engine() else { return };
    let state = state(engine);
    for body in [
        json!({ "text": "hello", "properties": [] }),
        json!({ "text": "   ", "properties": ["a"] }),
        json!({ "text": "hello", "properties": [""] }),
        json!({ "text": "hello", "properties": ["a"], "threshold": 4 }),
        json!({ "text": "hello", "properties": [{ "name": "a", "dtype": "int" }] }),
    ] {
        let request: ExtractRequest = serde_json::from_value(body.clone()).expect("request");
        assert!(
            decisions::extract(&state, &request.text, &request).is_err(),
            "{body} should be rejected"
        );
    }
}

#[actix_web::test]
async fn extract_over_http_returns_json() {
    let Some(engine) = engine_async().await else {
        return;
    };
    let state = Arc::new(state(engine));
    let app = actix_web::test::init_service(
        actix_web::App::new()
            .app_data(actix_web::web::Data::from(state.clone()))
            .configure(|config| server::configure(config, None)),
    )
    .await;

    let request = actix_web::test::TestRequest::post()
        .uri("/v1/extract")
        .set_json(json!({
            "text": "the tool costs 2000 and you need to pay taxes of 210",
            "properties": ["taxes", "costs"]
        }))
        .to_request();
    let response = actix_web::test::call_service(&app, request).await;
    assert!(response.status().is_success());
    let body: Value = actix_web::test::read_body_json(response).await;
    assert!(body.is_object(), "{body}");
    assert_eq!(
        body.as_object().map(serde_json::Map::len),
        Some(2),
        "{body}"
    );

    let invalid = actix_web::test::TestRequest::post()
        .uri("/v1/extract")
        .set_json(json!({ "text": "hello" }))
        .to_request();
    let response = actix_web::test::call_service(&app, invalid).await;
    assert_eq!(response.status(), actix_web::http::StatusCode::BAD_REQUEST);
}
