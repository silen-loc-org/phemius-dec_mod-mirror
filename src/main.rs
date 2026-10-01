use actix_web::{App, HttpResponse, HttpServer, Responder, web};
use flate2::read::GzDecoder;
use maud::{DOCTYPE, Markup, html};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{Arc, Mutex},
};
use tar::Archive;

const CSS: &str = include_str!("../static/app.css");
const HTMX: &str = include_str!("../static/htmx.min.js");
const LAYA_BUNDLE: &[u8] = include_bytes!(env!("LAYA_BUNDLE_PATH"));

#[derive(Debug, Deserialize, Serialize)]
struct DecisionRequest {
    input: String,
    #[serde(default = "default_decision")]
    decision: String,
    #[serde(default)]
    options: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct DecisionForm {
    input: String,
    decision: String,
    #[serde(default)]
    options: String,
}

fn default_decision() -> String {
    "support_route".to_owned()
}

#[derive(Debug, Serialize, Deserialize)]
struct DecisionResponse {
    decision: String,
    value: serde_json::Value,
    confidence: f64,
    explanation: String,
    local: bool,
    engine: String,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: String,
}

struct LayaWorker {
    _child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
}

struct AppState {
    laya: Option<Arc<Mutex<LayaWorker>>>,
}

impl LayaWorker {
    fn start(worker_path: &Path, model_path: &Path) -> io::Result<Self> {
        let mut child = Command::new(worker_path)
            .env("LAYA_MODEL_PATH", model_path)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("USE_TF", "0")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;

        let input = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("could not open Laya worker stdin"))?;
        let output = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("could not open Laya worker stdout"))?;
        Ok(Self {
            _child: child,
            input: BufWriter::new(input),
            output: BufReader::new(output),
        })
    }

    fn decide(&mut self, request: &DecisionRequest) -> io::Result<DecisionResponse> {
        serde_json::to_writer(&mut self.input, request)?;
        self.input.write_all(b"\n")?;
        self.input.flush()?;

        let mut response = String::new();
        if self.output.read_line(&mut response)? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Laya worker stopped unexpectedly",
            ));
        }
        let response: serde_json::Value =
            serde_json::from_str(&response).map_err(io::Error::other)?;
        if let Some(error) = response.get("error").and_then(serde_json::Value::as_str) {
            return Err(io::Error::other(error.to_owned()));
        }
        serde_json::from_value(response).map_err(io::Error::other)
    }
}

async fn index() -> impl Responder {
    HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(page().into_string())
}

async fn stylesheet() -> impl Responder {
    HttpResponse::Ok()
        .content_type("text/css; charset=utf-8")
        .body(CSS)
}

async fn htmx() -> impl Responder {
    HttpResponse::Ok()
        .content_type("text/javascript; charset=utf-8")
        .body(HTMX)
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

    let result = match make_decision(&state, request).await {
        Ok(result) => result_markup(&result),
        Err(error) => error_markup(&error),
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
    match make_decision(&state, request.into_inner()).await {
        Ok(result) => HttpResponse::Ok().json(result),
        Err(error) => HttpResponse::BadRequest().json(ErrorResponse { error }),
    }
}

async fn make_decision(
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

fn page() -> Markup {
    html! {
        (DOCTYPE)
        html lang="en" {
            head {
                meta charset="utf-8";
                meta name="viewport" content="width=device-width, initial-scale=1";
                meta name="theme-color" content="#101317";
                title { "Local Decisions" }
                link rel="stylesheet" href="/app.css";
                script src="/htmx.min.js" {}
            }
            body {
                main class="shell" {
                    header class="hero" {
                        p class="eyebrow" { span class="status-dot" {} "LOCAL DECISION LAB" }
                        h1 { "Make a decision." }
                        p class="intro" {
                            "Try the local engine with a support request, a sentiment check, or your own choices."
                        }
                    }
                    section class="workspace" aria-label="Decision tester" {
                        div class="section-heading" {
                            div {
                                p class="step" { "01 / INPUT" }
                                h2 { "What should we decide?" }
                            }
                            span class="local-badge" { span class="status-dot" {} "STAYS LOCAL" }
                        }
                        form class="form-card"
                            hx-post="/decide/ui"
                            hx-target="#result"
                            hx-swap="innerHTML"
                            hx-sync="this:replace" {
                            div class="field-row" {
                                div class="field" {
                                    label for="decision" { "Decision type" }
                                    select id="decision" name="decision" {
                                        option value="support_route" selected { "Support route" }
                                        option value="sentiment" { "Sentiment" }
                                        option value="urgency" { "Urgency" }
                                        option value="classify" { "Custom choices" }
                                    }
                                }
                                div class="field" {
                                    label for="options" { "Your choices" }
                                    input id="options" name="options" placeholder="billing, technical, sales";
                                    p class="field-hint" { "Optional · comma-separated for custom choices" }
                                }
                            }
                            div class="field" {
                                label for="input" { "Input text" }
                                textarea id="input" name="input" required rows="6"
                                    placeholder="Example: I was charged twice for my subscription. Please refund one payment." {}
                                p class="field-hint" { "Try different wording to compare how each decision type behaves." }
                            }
                            div class="form-footer" {
                                p class="privacy-note" { "↳ Processed on this machine" }
                                button type="submit" class="submit-button" {
                                    span class="button-label" { "Run decision" }
                                    span class="button-loading" { "Deciding…" }
                                    span class="button-arrow" { "→" }
                                }
                            }
                        }
                        div id="result" class="result-slot" aria-live="polite" {
                            (empty_result())
                        }
                    }
                    footer { "LOCAL DECISIONS" span { "·" } "STRUCTURED OUTPUT, NO CHAT" }
                }
            }
        }
    }
}

fn empty_result() -> Markup {
    html! {
        div class="empty-result" {
            span class="empty-icon" { "↳" }
            div {
                p class="empty-title" { "Your result will appear here" }
                p class="empty-copy" { "Choose a decision type and enter some text to get started." }
            }
        }
    }
}

fn result_markup(result: &DecisionResponse) -> Markup {
    let value = result
        .value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| result.value.to_string());
    let engine = "LAYA MODEL";
    html! {
        section class="decision-result" {
            div class="result-topline" {
                p class="step" { "02 / DECISION" }
                span class="engine-tag" { span class="status-dot" {} (engine) }
            }
            p class="result-type" { (result.decision.replace('_', " ")) }
            p class="result-value" { (value) }
            div class="confidence-row" {
                div class="confidence-track" {
                    span style=(format!("width: {:.0}%", result.confidence.clamp(0.0, 1.0) * 100.0)) {}
                }
                span class="confidence-value" { (format!("{:.0}%", result.confidence * 100.0)) }
                span class="confidence-label" { "model confidence" }
            }
            p class="explanation" { (result.explanation) }
        }
    }
}

fn error_markup(error: &str) -> Markup {
    html! {
        section class="decision-result error-result" {
            p class="step" { "INPUT NEEDED" }
            p class="error-message" { (error) }
        }
    }
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    let address = "127.0.0.1:8080";
    let (worker_path, model_path) = install_laya_bundle()?;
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

fn install_laya_bundle() -> io::Result<(PathBuf, PathBuf)> {
    let app_dir = cache_dir()
        .join("local-decisions")
        .join(env!("LAYA_BUNDLE_ID"));
    let worker_name = if cfg!(windows) {
        "laya-worker/laya-worker.exe"
    } else {
        "laya-worker/laya-worker"
    };
    if bundle_is_installed(&app_dir, worker_name) {
        return Ok((
            app_dir.join("runtime").join(worker_name),
            app_dir.join("model"),
        ));
    }

    let parent = app_dir
        .parent()
        .ok_or_else(|| io::Error::other("could not determine app cache directory"))?;
    fs::create_dir_all(parent)?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staging = parent.join(format!(".laya-{}-{nonce}", std::process::id()));
    fs::create_dir(&staging)?;
    let decoder = GzDecoder::new(LAYA_BUNDLE);
    let mut archive = Archive::new(decoder);
    if let Err(error) = archive.unpack(&staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    let worker_path = staging.join("runtime").join(worker_name);
    if !bundle_is_installed(&staging, worker_name) {
        let _ = fs::remove_dir_all(&staging);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "embedded Laya runtime bundle is incomplete",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(&worker_path)?.permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&worker_path, permissions)?;
    }
    if app_dir.exists() {
        fs::remove_dir_all(&app_dir)?;
    }
    match fs::rename(&staging, &app_dir) {
        Ok(()) => {}
        Err(error) if bundle_is_installed(&app_dir, worker_name) => {
            let _ = fs::remove_dir_all(&staging);
            let _ = error;
        }
        Err(error) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(error);
        }
    }
    Ok((
        app_dir.join("runtime").join(worker_name),
        app_dir.join("model"),
    ))
}

fn bundle_is_installed(directory: &Path, worker_name: &str) -> bool {
    directory.join("runtime").join(worker_name).is_file()
        && directory.join("model/model.safetensors").is_file()
        && directory.join("model/rl_agent_config.json").is_file()
        && directory.join("model/encoder/config.json").is_file()
        && directory.join("model/tokenizer/tokenizer.json").is_file()
}

fn cache_dir() -> PathBuf {
    if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir)
    } else if cfg!(target_os = "macos") {
        env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir)
            .join("Library/Caches")
    } else {
        env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
            .unwrap_or_else(env::temp_dir)
    }
}
