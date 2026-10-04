//! Runtime configuration.
//!
//! Every knob is an environment variable so the same binary works from `mise`
//! during development and from the container image in production. The model
//! weights are never baked into the image: they are downloaded on startup into
//! `MODEL_DIR` (default `<STORAGE_DIR>/<MODEL_REPO>`) when missing.

use std::env;
use std::path::{Path, PathBuf};

const DEFAULT_MODEL_REPO: &str = "fastino/GLiNER2.5-Decide";
const DEFAULT_STORAGE_DIR: &str = "/storage";
const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const DEFAULT_PORT: u16 = 8080;

#[derive(Debug, Clone)]
pub struct Config {
    /// TCP port for the HTTP server.
    pub port: u16,
    /// Root directory that holds downloaded model directories.
    pub storage_dir: PathBuf,
    /// Hub repository the weights are fetched from.
    pub model_repo: String,
    /// Directory the checkpoint is read from, and downloaded into when incomplete.
    pub model_dir: PathBuf,
    /// Hub endpoint, overridable for mirrors.
    pub hf_endpoint: String,
    /// Key the `/v1` routes require from `API_KEY`; the `/` playground embeds it.
    pub api_key: Option<String>,
    /// Optional Hub token for gated repositories.
    pub hf_token: Option<String>,
}

impl Config {
    /// Read the configuration from the environment.
    ///
    /// # Errors
    /// Returns a message when `PORT` is not a TCP port.
    pub fn from_env() -> Result<Self, String> {
        let port = match env::var("PORT") {
            Ok(value) => value
                .parse::<u16>()
                .map_err(|error| format!("PORT must be a TCP port: {error}"))?,
            Err(_) => DEFAULT_PORT,
        };

        let model_repo = var_or("MODEL_REPO", DEFAULT_MODEL_REPO);
        let storage_dir = PathBuf::from(var_or("STORAGE_DIR", DEFAULT_STORAGE_DIR));
        let model_dir = match env::var("MODEL_DIR") {
            Ok(value) => PathBuf::from(value),
            Err(_) => storage_dir.join(&model_repo),
        };

        Ok(Self {
            port,
            storage_dir,
            model_repo,
            model_dir,
            hf_endpoint: var_or("HF_ENDPOINT", DEFAULT_HF_ENDPOINT)
                .trim_end_matches('/')
                .to_owned(),
            api_key: env::var("API_KEY")
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|key| !key.is_empty()),
            hf_token: env::var("HF_TOKEN").ok().filter(|token| !token.is_empty()),
        })
    }

    /// Human readable label used in `/health` and log lines.
    #[must_use]
    pub fn model_label(&self) -> String {
        format!("{} at {}", self.model_repo, display(&self.model_dir))
    }
}

fn var_or(name: &str, fallback: &str) -> String {
    env::var(name)
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| fallback.to_owned())
}

fn display(path: &Path) -> String {
    path.canonicalize().map_or_else(
        |_| path.display().to_string(),
        |resolved| resolved.display().to_string(),
    )
}
