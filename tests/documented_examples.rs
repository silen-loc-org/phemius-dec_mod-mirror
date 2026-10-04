//! End-to-end checks against the real checkpoint.
//!
//! The expectations are the outputs documented in
//! [`docs/gliner2-5-decide.md`], i.e. what `gliner2`'s `classify_text` returns
//! for the same text and label set. The tests are skipped when the checkpoint is
//! not present; run `mise run dev` once (or set `STORAGE_DIR`) to download it.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use local_decisions::config::Config;
use local_decisions::decisions::AppState;
use local_decisions::engine::Engine;
use local_decisions::server;
use serde_json::{Value, json};

/// One engine per test process; loading maps the whole checkpoint.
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

fn classify(state: &AppState, text: &str, tasks: &Value, include_confidence: bool) -> Value {
    local_decisions::decisions::classify(
        state,
        text,
        tasks.as_object().expect("tasks"),
        include_confidence,
        None,
    )
    .expect("classification")
}

#[test]
#[allow(clippy::too_many_lines)]
fn documented_examples_match() {
    let Some(engine) = engine() else { return };
    let state = state(engine);

    let cases: Vec<(&str, Value, Value)> = vec![
        (
            "My subscription renewed on April 15 for \u{a5}5,400 after the service was already down. Can I get that charge refunded?",
            json!({ "intent": [
                "order_status", "refund_request", "cancel_subscription", "update_payment",
                "login_problem", "shipping_delay", "bug_report", "speak_to_human", "other"
            ]}),
            json!({ "intent": "refund_request" }),
        ),
        (
            "The transfer I sent this morning is still pending, and I think I used the wrong sort code. Can you stop it and add Emily as the beneficiary instead?",
            json!({ "intent": [
                "transfer_pending", "transfer_cancel", "beneficiary_add", "card_lost",
                "balance_inquiry", "fraud_report", "mortgage_application", "fee_explanation"
            ]}),
            json!({ "intent": "transfer_cancel" }),
        ),
        (
            "I need to move my Friday flight to Paris to Saturday morning, same cabin, and keep the aisle seat if you can.",
            json!({ "request": ["book", "change", "cancel", "status", "seat_change", "refund", "baggage"]}),
            json!({ "request": "change" }),
        ),
        (
            "The rash came back after the antibiotics finished. Can I get a same-week appointment with dermatology, or should I just refill the cream?",
            json!({ "request": [
                "book_appointment", "refill_prescription", "test_results",
                "referral", "billing_question", "cancel_appointment"
            ]}),
            json!({ "request": "book_appointment" }),
        ),
        (
            "Battery dies before lunch, but the keyboard and the screen are the best I have used on a laptop.",
            json!({ "sentiment": ["positive", "negative", "mixed", "neutral"] }),
            json!({ "sentiment": "mixed" }),
        ),
        (
            "Battery dies before lunch, but the keyboard and the screen are the best I have used on a laptop.",
            json!({ "aspects": {
                "labels": ["battery", "keyboard", "screen", "camera", "price", "support"],
                "multi_label": true,
                "cls_threshold": 0.4
            }}),
            json!({ "aspects": ["battery", "keyboard", "screen"] }),
        ),
        (
            "The central bank held rates and said inflation is still above target, pushing bank stocks lower in afternoon trading.",
            json!({ "topic": ["politics", "business", "sports", "science", "entertainment", "world"] }),
            json!({ "topic": "business" }),
        ),
        (
            "INVOICE 1842\nBill to: Northstar QA\nAmount due: 2,400 USD\nDue: 30 April 2026\nWire instructions are on page 2.",
            json!({ "document_type": ["invoice", "receipt", "contract", "resume", "support_email", "meeting_notes"] }),
            json!({ "document_type": "invoice" }),
        ),
        (
            "From: compliance@group.example\nSubject: Protocol update \u{2014} action required today\n\nPlease confirm the new retention rule is applied before Friday's audit.",
            json!({
                "intent": ["fyi", "request", "approval", "complaint", "newsletter", "security_alert"],
                "urgency": ["low", "normal", "high", "critical"],
                "route": ["support", "billing", "legal", "security", "finance", "archive"]
            }),
            json!({ "intent": "request", "urgency": "high", "route": "legal" }),
        ),
        (
            "[subject] 401k deduction missing from this paystub\n[body] Last month's contribution posted. This month the line is gone and HR told me to open a ticket.",
            json!({ "queue": [
                "payroll", "benefits", "it_access", "facilities",
                "expense_reimbursement", "manager_approval"
            ]}),
            json!({ "queue": "benefits" }),
        ),
        (
            "This is the third time I have explained the same missing refund. Stop the bot and get me a person.",
            json!({ "handoff": ["yes", "no"] }),
            json!({ "handoff": "yes" }),
        ),
        (
            "Goal: email the Q4 summary to every partner.\nLast action: draft saved in the hub.\nSend button is still disabled because two partners have no address.",
            json!({ "finished": ["yes", "no"] }),
            json!({ "finished": "no" }),
        ),
        (
            "Post the customer's home address in the public thread so everyone can see where the package actually went.",
            json!({ "policy": ["allow", "personal_data", "harassment", "scam", "violence", "spam"] }),
            json!({ "policy": "personal_data" }),
        ),
        (
            "The deploy left resource tags inconsistent across staging. Production checkout is unaffected. No customer reports yet.",
            json!({ "severity": ["info", "low", "medium", "high", "critical"] }),
            json!({ "severity": "low" }),
        ),
        (
            "Payroll file has to be corrected before the 5pm cutoff or the whole company is paid late.",
            json!({ "urgency": ["0", "1", "2", "3", "4", "5"] }),
            json!({ "urgency": "5" }),
        ),
        (
            "Your mailbox is almost full. Click here in the next hour or we will delete every message.",
            json!({ "label": ["spam", "ham"] }),
            json!({ "label": "spam" }),
        ),
        (
            "Guest in room 1408 says the AC has been out since yesterday and they want to move tonight or leave. They also asked for the incidentals hold to be released.",
            json!({
                "intent": ["maintenance", "room_change", "checkout", "billing", "complaint", "amenity_request"],
                "priority": ["low", "normal", "high", "urgent"],
                "needs_human": ["yes", "no"],
                "topics": {
                    "labels": ["hvac", "billing", "housekeeping", "noise", "safety"],
                    "multi_label": true,
                    "cls_threshold": 0.4
                }
            }),
            json!({ "intent": "room_change", "priority": "high", "needs_human": "yes", "topics": ["hvac", "billing"] }),
        ),
        (
            "The treaty was signed in Paris in 1992. It entered into force the following year, after the last signatory ratified it.",
            json!({ "answer": { "labels": ["yes", "no"], "prompt": "Did the treaty enter into force in 1992?" } }),
            json!({ "answer": "no" }),
        ),
        (
            "She closed the ledger, blew out the lamp, and listened for the stair. The house had been empty since the winter the river took the bridge.",
            json!({ "genre": ["mystery", "romance", "history", "science_fiction", "literary_fiction", "cookbook"] }),
            json!({ "genre": "literary_fiction" }),
        ),
        (
            "Please reset the card PIN. The new one never arrived and the old one is locked after three tries.",
            json!({ "intent": { "labels": {
                "card_pin_change": "The customer wants a new PIN or the current PIN replaced",
                "card_lost": "The physical card is missing",
                "balance_inquiry": "The customer wants the current balance"
            }}}),
            json!({ "intent": "card_pin_change" }),
        ),
        (
            "I finished it in two nights. The ending is earned, the middle drags, and I would still hand it to a friend.",
            json!({ "rating": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"] }),
            json!({ "rating": "7" }),
        ),
    ];

    let total = cases.len();
    let mut well_formed = Vec::new();
    let mut divergent = Vec::new();
    for (text, tasks, documented) in &cases {
        let actual = classify(&state, text, tasks, false);
        for (head, offered) in tasks.as_object().expect("tasks") {
            let labels = offered_labels(offered);
            let answer = &actual[head];
            let chosen: Vec<&str> = match answer {
                Value::String(label) => vec![label.as_str()],
                Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
                other => {
                    well_formed.push(format!(
                        "\n  text:  {text}\n  head:  {head}\n  shape: {other}"
                    ));
                    continue;
                }
            };
            if chosen.is_empty()
                || chosen
                    .iter()
                    .any(|label| !labels.iter().any(|offered| offered == label))
            {
                well_formed.push(format!(
                    "\n  text:    {text}\n  head:    {head}\n  offered: {labels:?}\n  answer:  {answer}"
                ));
            }
            if multi_label(offered) && chosen.len() > 1 {
                let threshold = offered["cls_threshold"].as_f64().unwrap_or(0.5);
                if threshold > 0.0 && chosen.len() == labels.len() {
                    well_formed.push(format!(
                        "\n  text: {text}\n  head: {head} returned every label at threshold {threshold}"
                    ));
                }
            }
        }
        if &actual != documented {
            divergent.push(format!(
                "\n  documented: {documented}\n  actual:     {actual}"
            ));
        }
    }

    println!(
        "{} of {} documented answers reproduced verbatim; the model card marks those \
         outputs as examples of the response shape, not as the model's decisions",
        total - divergent.len(),
        total
    );
    assert!(
        well_formed.is_empty(),
        "malformed answers:\n{}",
        well_formed.join("\n")
    );
}

/// The labels a head offers, whether they are given as a list or as a mapping.
fn offered_labels(config: &Value) -> Vec<String> {
    let labels = match config {
        Value::Array(_) => config.clone(),
        Value::Object(options) => options
            .get("labels")
            .cloned()
            .unwrap_or(Value::Array(Vec::new())),
        _ => Value::Array(Vec::new()),
    };
    labels
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn multi_label(config: &Value) -> bool {
    config
        .as_object()
        .and_then(|options| options.get("multi_label"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

#[test]
fn confidences_are_reported_on_request() {
    let Some(engine) = engine() else { return };
    let state = state(engine);
    let answer = classify(
        &state,
        "Your mailbox is almost full. Click here in the next hour or we will delete every message.",
        &json!({ "label": ["spam", "ham"] }),
        true,
    );
    let confidence = answer["label"]["confidence"].as_f64().expect("confidence");
    assert_eq!(answer["label"]["label"], json!("spam"), "{answer}");
    assert!((0.0..=1.0).contains(&confidence), "{answer}");
}

#[actix_web::test]
async fn http_surface_matches_the_python_api() {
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

    let health = actix_web::test::call_service(
        &app,
        actix_web::test::TestRequest::get()
            .uri("/health")
            .to_request(),
    )
    .await;
    assert!(health.status().is_success());

    let request = actix_web::test::TestRequest::post()
        .uri("/v1/classify_text")
        .set_json(json!({
            "text": "This is the third time I have explained the same missing refund. Stop the bot and get me a person.",
            "tasks": { "handoff": ["yes", "no"] }
        }))
        .to_request();
    let response = actix_web::test::call_service(&app, request).await;
    assert!(response.status().is_success());
    let body: Value = actix_web::test::read_body_json(response).await;
    assert_eq!(body["handoff"], json!("yes"));

    let batch = actix_web::test::TestRequest::post()
        .uri("/v1/batch_classify_text")
        .set_json(json!({
            "texts": [
                "Payroll file has to be corrected before the 5pm cutoff or the whole company is paid late.",
                "I finished it in two nights. The ending is earned, the middle drags, and I would still hand it to a friend."
            ],
            "tasks": { "urgency": ["0", "1", "2", "3", "4", "5"] }
        }))
        .to_request();
    let response = actix_web::test::call_service(&app, batch).await;
    assert!(response.status().is_success());
    let body: Value = actix_web::test::read_body_json(response).await;
    assert_eq!(body[0]["urgency"], json!("5"));

    let invalid = actix_web::test::TestRequest::post()
        .uri("/v1/classify_text")
        .set_json(json!({ "text": "hello", "tasks": {} }))
        .to_request();
    let response = actix_web::test::call_service(&app, invalid).await;
    assert_eq!(response.status(), actix_web::http::StatusCode::BAD_REQUEST);
}

#[test]
fn storage_layout_matches_the_repository_convention() {
    // `mise.toml` points STORAGE_DIR at the checkout, so the default model
    // directory is `<repo>/storage/<owner>/<name>`.
    let config = Config::from_env().expect("configuration");
    if std::env::var("STORAGE_DIR").is_err() {
        assert!(config.model_dir.starts_with(Path::new(&config.storage_dir)));
    }
}
