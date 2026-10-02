//! Download-on-start model provisioning.
//!
//! The container image ships no weights. On startup every file listed here is
//! checked in [`crate::config::Config::model_dir`] and downloaded from the Hub
//! when it is missing or empty. Downloads stream to a `.part` file and are
//! renamed into place, so an interrupted start never leaves a truncated
//! checkpoint behind.

use std::path::{Path, PathBuf};

use futures_util::StreamExt;
use tokio::io::AsyncWriteExt;

/// Files that make up a `gliner2` span checkpoint, in load order.
const FILES: [&str; 4] = [
    "config.json",
    "encoder_config/config.json",
    "tokenizer.json",
    "model.safetensors",
];

/// Ensure every checkpoint file is present in `model_dir`, downloading what is missing.
pub(crate) async fn ensure(
    model_dir: &Path,
    repo: &str,
    endpoint: &str,
    token: Option<&str>,
) -> Result<(), String> {
    std::fs::create_dir_all(model_dir.join("encoder_config"))
        .map_err(|error| format!("cannot create {}: {error}", model_dir.display()))?;

    let client = reqwest::Client::builder()
        .user_agent(concat!("local-decisions/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| format!("cannot build HTTP client: {error}"))?;

    for file in FILES {
        let destination = model_dir.join(file);
        if is_present(&destination) {
            log::debug!("{} is already present", destination.display());
            continue;
        }
        log::info!("downloading {repo}/{file}");
        download(&client, repo, endpoint, token, file, &destination).await?;
    }
    Ok(())
}

fn is_present(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.len() > 0)
}

async fn download(
    client: &reqwest::Client,
    repo: &str,
    endpoint: &str,
    token: Option<&str>,
    file: &str,
    destination: &Path,
) -> Result<(), String> {
    const ATTEMPTS: usize = 5;

    let partial = partial_path(destination);
    let mut last_error = String::new();
    for attempt in 1..=ATTEMPTS {
        match transfer(client, repo, endpoint, token, file, destination, &partial).await {
            Ok(bytes) => {
                log::info!("stored {file} ({bytes} bytes)");
                return Ok(());
            }
            Err(error) => {
                log::warn!("download of {file} failed ({attempt}/{ATTEMPTS}): {error}");
                last_error = error;
            }
        }
    }
    Err(last_error)
}

/// One download pass, resuming a previous `.part` file when the server allows it.
async fn transfer(
    client: &reqwest::Client,
    repo: &str,
    endpoint: &str,
    token: Option<&str>,
    file: &str,
    destination: &Path,
    partial: &Path,
) -> Result<u64, String> {
    let url = format!("{endpoint}/{repo}/resolve/main/{file}");
    let resumed = std::fs::metadata(partial).map_or(0, |meta| meta.len());
    let mut request = client.get(&url);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    if resumed > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={resumed}-"));
    }

    let response = request
        .send()
        .await
        .map_err(|error| format!("cannot fetch {url}: {error}"))?;
    if !response.status().is_success() {
        return Err(format!("{url} returned {}", response.status()));
    }
    let appending = response.status() == reqwest::StatusCode::PARTIAL_CONTENT;

    let mut file_out = open(partial, appending)?;
    let mut written = if appending { resumed } else { 0 };
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| format!("transfer of {file} failed: {error}"))?;
        file_out
            .write_all(&chunk)
            .await
            .map_err(|error| format!("cannot write {}: {error}", partial.display()))?;
        written += chunk.len() as u64;
    }
    file_out
        .flush()
        .await
        .map_err(|error| format!("cannot flush {}: {error}", partial.display()))?;
    drop(file_out);

    if written == 0 {
        return Err(format!("{file} downloaded empty"));
    }
    tokio::fs::rename(partial, destination)
        .await
        .map_err(|error| format!("cannot move {} into place: {error}", partial.display()))?;
    Ok(written)
}

fn open(path: &Path, appending: bool) -> Result<tokio::fs::File, String> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true);
    if appending {
        options.append(true);
    } else {
        options.truncate(true);
    }
    Ok(tokio::fs::File::from_std(options.open(path).map_err(
        |error| format!("cannot open {}: {error}", path.display()),
    )?))
}

fn partial_path(destination: &Path) -> PathBuf {
    let mut name = destination.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}
