use std::{
    env, fs,
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use flate2::read::GzDecoder;
use tar::Archive;

use crate::decisions::{DecisionRequest, DecisionResponse};

const LAYA_BUNDLE: &[u8] = include_bytes!(env!("LAYA_BUNDLE_PATH"));

pub(crate) struct LayaWorker {
    _child: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl LayaWorker {
    pub(crate) fn start(worker_path: &Path, model_path: &Path) -> io::Result<Self> {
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

    pub(crate) fn decide(&mut self, request: &DecisionRequest) -> io::Result<DecisionResponse> {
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

pub(crate) fn install_bundle() -> io::Result<(PathBuf, PathBuf)> {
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
    if let Some(directory) = env::var_os("LAYA_CACHE_DIR").filter(|path| !path.is_empty()) {
        return PathBuf::from(directory);
    }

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
