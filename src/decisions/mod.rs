use std::sync::Arc;

use actix_web::web;
use serde::{Deserialize, Serialize};

use crate::laya::LayaWorker;

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct DecisionRequest {
    pub(crate) input: String,
    #[serde(default = "default_decision")]
    pub(crate) decision: String,
    #[serde(default)]
    pub(crate) options: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct DecisionForm {
    pub(crate) input: String,
    pub(crate) decision: String,
    #[serde(default)]
    pub(crate) options: String,
}

fn default_decision() -> String {
    "support_route".to_owned()
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct DecisionResponse {
    pub(crate) decision: String,
    pub(crate) value: serde_json::Value,
    pub(crate) confidence: f64,
    pub(crate) explanation: String,
    pub(crate) local: bool,
    pub(crate) engine: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct ErrorResponse {
    pub(crate) error: String,
}

pub(crate) struct AppState {
    pub(crate) laya: Option<Arc<std::sync::Mutex<LayaWorker>>>,
}

pub(crate) async fn make_decision(
    state: &AppState,
    request: DecisionRequest,
) -> Result<DecisionResponse, String> {
    let input = request.input.trim();
    if input.is_empty() {
        return Err("input must not be empty".to_owned());
    }
    if !matches!(
        request.decision.as_str(),
        "support_route" | "sentiment" | "urgency" | "classify"
    ) {
        return Err(format!(
            "unknown decision '{}'; use support_route, sentiment, urgency, or classify",
            request.decision
        ));
    }
    if request.decision == "classify" && request.options.is_empty() {
        return Err("options must contain at least one choice for classify".to_owned());
    }

    if let Some(worker) = &state.laya {
        let worker = Arc::clone(worker);
        return web::block(move || worker.lock().unwrap().decide(&request))
            .await
            .map_err(|error| format!("local Laya worker failed: {error}"))?
            .map_err(|error| format!("local Laya inference failed: {error}"));
    }

    Err("the embedded Laya model is unavailable in this compile-only build".to_owned())
}
