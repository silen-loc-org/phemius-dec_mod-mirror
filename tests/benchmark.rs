//! Exact-match accuracy on `fastino/fast-decisions`.
//!
//! The model card reports **60.2%** average exact match over the 17 domains of
//! `fastino/fast-decisions`; this harness reproduces that number with the Rust
//! engine, which is the strongest available check that the port is faithful.
//!
//! It is ignored by default because it needs the dataset next to the
//! checkpoint:
//!
//! ```sh
//! curl -sL -o storage/fastino/fast-decisions/support_intent.jsonl \
//!   https://huggingface.co/datasets/fastino/fast-decisions/resolve/main/support_intent.jsonl
//! cargo test --release --test benchmark -- --ignored --nocapture
//! ```
//!
//! Set `BENCHMARK_DIR` to read the JSONL files from somewhere else.

#![allow(clippy::cast_precision_loss, clippy::format_push_string)]

use std::path::PathBuf;

use local_decisions::config::Config;
use local_decisions::decisions::{self, AppState};
use local_decisions::engine::Engine;
use serde_json::{Value, json};
use std::sync::Arc;

const DOMAINS: [&str; 17] = [
    "agent_handoff",
    "banking_intent",
    "benefits_request",
    "clinic_request",
    "document_type",
    "email_triage",
    "news_topic",
    "paper_field",
    "product_feedback",
    "restaurant_review",
    "review_sentiment",
    "screen_tags",
    "sports_recap",
    "support_intent",
    "support_topic",
    "ticket_route",
    "travel_request",
];

/// The accuracy the model card reports for this checkpoint.
const PUBLISHED: f64 = 60.2;

fn benchmark_dir() -> PathBuf {
    match std::env::var("BENCHMARK_DIR") {
        Ok(dir) => PathBuf::from(dir),
        Err(_) => Config::from_env()
            .expect("config")
            .model_dir
            .parent()
            .map_or_else(
                || PathBuf::from("."),
                |parent| parent.join("fastino/fast-decisions"),
            ),
    }
}

#[test]
#[ignore = "needs the fast-decisions dataset"]
fn exact_match_accuracy_matches_the_model_card() {
    let config = Config::from_env().expect("config");
    let engine = Arc::new(
        actix_web::rt::System::new()
            .block_on(Engine::load(&config))
            .expect("engine"),
    );
    let state = AppState {
        engine,
        gate: std::sync::Mutex::new(()),
    };
    let directory = benchmark_dir();

    let mut total_correct = 0usize;
    let mut total_rows = 0usize;
    let mut per_domain = Vec::new();

    for domain in DOMAINS {
        let path = directory.join(format!("{domain}.jsonl"));
        let Ok(raw) = std::fs::read_to_string(&path) else {
            eprintln!("skipping {domain}: {} not found", path.display());
            continue;
        };

        let mut correct = 0usize;
        let mut rows = 0usize;
        for line in raw.lines().filter(|line| !line.trim().is_empty()) {
            let row: Value = serde_json::from_str(line).expect("jsonl row");
            let classifications = row["output"]["classifications"].as_array().expect("heads");

            let mut tasks = serde_json::Map::new();
            let mut expected: Vec<(String, Vec<String>)> = Vec::new();
            for head in classifications {
                let task = head["task"].as_str().expect("task").to_owned();
                let labels: Vec<&str> = head["labels"]
                    .as_array()
                    .expect("labels")
                    .iter()
                    .filter_map(Value::as_str)
                    .collect();
                let multi_label = head["multi_label"].as_bool().unwrap_or(false);
                let threshold = head["cls_threshold"].as_f64().unwrap_or(0.5);
                let gold: Vec<String> = head["true_label"]
                    .as_array()
                    .expect("true_label")
                    .iter()
                    .filter_map(|value| value.as_str().map(ToString::to_string))
                    .collect();

                tasks.insert(
                    task.clone(),
                    json!({
                        "labels": labels,
                        "multi_label": multi_label,
                        "cls_threshold": threshold
                    }),
                );
                expected.push((task, gold));
            }

            let answer = decisions::classify(
                &state,
                row["input"].as_str().expect("input"),
                &tasks,
                false,
                None,
            )
            .expect("classification");

            let mut hits = 0usize;
            for (task, gold) in &expected {
                if predicted(&answer[task]) == gold.iter().map(String::as_str).collect::<Vec<_>>() {
                    hits += 1;
                }
            }
            if hits == expected.len() {
                correct += 1;
            }
            rows += 1;
        }

        let accuracy = 100.0 * correct as f64 / rows.max(1) as f64;
        per_domain.push((domain, correct, rows, accuracy));
        total_correct += correct;
        total_rows += rows;
    }

    let mut report = String::new();
    for (domain, correct, rows, accuracy) in &per_domain {
        report.push_str(&format!(
            "{domain:<20} {accuracy:>5.1}%  ({correct}/{rows})\n"
        ));
    }
    let average = 100.0 * total_correct as f64 / total_rows.max(1) as f64;
    report.push_str(&format!(
        "\naverage over {total_rows} rows: {average:.1}% (model card: {PUBLISHED:.1}%)\n"
    ));
    println!("{report}");

    // The published average is a benchmark, not a guarantee: allow a couple of
    // points of drift, but a broken port lands far below this band.
    assert!(
        (average - PUBLISHED).abs() < 5.0,
        "average exact match {average:.1}% is not close to the published {PUBLISHED:.1}%"
    );
}

/// Read the labels out of a formatted answer, which is a string or a list.
fn predicted(value: &Value) -> Vec<&str> {
    match value {
        Value::String(label) => vec![label.as_str()],
        Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}
