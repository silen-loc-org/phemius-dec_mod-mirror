use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const MODEL_REVISION: &str = "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851";
const LAYA_VERSION: &str = "0.3.22";
const TORCH_VERSION: &str = "2.7.1";
const TRANSFORMERS_VERSION: &str = "4.57.1";
const SAFETENSORS_VERSION: &str = "0.6.2";
const HUB_VERSION: &str = "0.36.0";
const NUMPY_VERSION: &str = "2.2.6";
const PYINSTALLER_VERSION: &str = "6.14.2";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=python/provision_laya.py");
    println!("cargo:rerun-if-changed=python/package_laya.py");
    println!("cargo:rerun-if-changed=python/laya_worker.py");
    println!("cargo:rerun-if-env-changed=LAYA_SKIP_BUNDLE");

    let host = env::var("HOST").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();
    if host != target && env::var_os("LAYA_SKIP_BUNDLE").is_none() {
        panic!(
            "standalone Laya packaging currently requires a native build (HOST={host}, TARGET={target}); build on the target platform instead"
        );
    }

    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"));
    let provisioner = manifest.join("python/provision_laya.py");
    let packager = manifest.join("python/package_laya.py");
    let venv = manifest.join(".venv");
    let python = venv_python(&venv);
    let model = manifest.join(".models/laya");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let bundle = out_dir.join("laya-bundle.tar.gz");

    if env::var_os("LAYA_SKIP_BUNDLE").is_some() {
        let compile_bundle = out_dir.join("laya-compile-only.tar.gz");
        println!(
            "cargo:warning=LAYA_SKIP_BUNDLE is set: this build is compile-only and will not launch."
        );
        fs::write(&compile_bundle, []).expect("write compile-only empty bundle");
        println!(
            "cargo:rustc-env=LAYA_BUNDLE_PATH={}",
            compile_bundle.display()
        );
        println!("cargo:rustc-env=LAYA_BUNDLE_ID=compile-only");
        return;
    }

    if !python.exists() {
        let system_python = find_python().unwrap_or_else(|| {
            panic!("Laya needs Python 3.10 or newer for its local inference runtime. Install Python 3.12 (or run via `mise run dev`, which selects it), then rebuild.")
        });
        println!("cargo:warning=Creating the project-local Python environment for Laya.");
        let status = Command::new(&system_python)
            .args(["-m", "venv"])
            .arg(&venv)
            .status()
            .unwrap_or_else(|error| {
                panic!("could not create the Laya Python environment: {error}")
            });
        if !status.success() {
            panic!(
                "creating the Laya Python environment failed; install the Python venv/ensurepip package and retry"
            );
        }
    }

    let ready = python.exists()
        && model.join("model.safetensors").exists()
        && model.join("rl_agent_config.json").exists()
        && model.join("encoder/config.json").exists()
        && model.join("tokenizer/tokenizer.json").exists();
    let worker = out_dir.join(if cfg!(windows) {
        "laya-worker.exe"
    } else {
        "laya-worker"
    });
    let id = bundle_id(&manifest);
    let stamp = out_dir.join("laya-bundle-id");
    let bundle_is_current = fs::read_to_string(&stamp).is_ok_and(|saved| saved == id);
    if ready && worker.exists() && bundle.exists() && bundle_is_current && bundle_is_valid(&bundle)
    {
        println!("cargo:rustc-env=LAYA_BUNDLE_PATH={}", bundle.display());
        println!("cargo:rustc-env=LAYA_BUNDLE_ID={id}");
        return;
    }

    println!(
        "cargo:warning=Building the standalone Laya runtime. The first build downloads several GB, freezes the Python runtime, and embeds the model in the executable."
    );
    let status = Command::new(&python)
        .arg(&provisioner)
        .arg(&model)
        .env("LAYA_VERSION", LAYA_VERSION)
        .env("TORCH_VERSION", TORCH_VERSION)
        .env("TRANSFORMERS_VERSION", TRANSFORMERS_VERSION)
        .env("SAFETENSORS_VERSION", SAFETENSORS_VERSION)
        .env("HUB_VERSION", HUB_VERSION)
        .env("NUMPY_VERSION", NUMPY_VERSION)
        .env("LAYA_MODEL_REVISION", MODEL_REVISION)
        .status()
        .unwrap_or_else(|error| panic!("could not start the Laya provisioner: {error}"));
    if !status.success() {
        panic!(
            "Laya provisioning failed. Fix the reported Python/package/network issue and rerun `cargo run`."
        );
    }

    let package_status = Command::new(&python)
        .arg(&packager)
        .arg(&manifest.join("python/laya_worker.py"))
        .arg(&model)
        .arg(&out_dir)
        .env("LAYA_MODEL_REVISION", MODEL_REVISION)
        .env("PYINSTALLER_VERSION", PYINSTALLER_VERSION)
        .status()
        .unwrap_or_else(|error| panic!("could not start the standalone Laya packager: {error}"));
    if !package_status.success() || !worker.exists() || !bundle.exists() {
        panic!(
            "packaging the standalone Laya runtime failed; see the Python packaging errors above."
        );
    }

    println!("cargo:rustc-env=LAYA_BUNDLE_PATH={}", bundle.display());
    fs::write(&stamp, &id).expect("write Laya bundle id");
    println!("cargo:rustc-env=LAYA_BUNDLE_ID={id}");
}

fn venv_python(venv: &Path) -> PathBuf {
    if cfg!(windows) {
        venv.join("Scripts/python.exe")
    } else {
        venv.join("bin/python")
    }
}

fn find_python() -> Option<PathBuf> {
    let candidates = if cfg!(windows) {
        vec!["python3.12", "python3", "python"]
    } else {
        vec!["python3.12", "python3.13", "python3"]
    };

    for candidate in candidates {
        let Ok(output) = Command::new(candidate).arg("--version").output() else {
            continue;
        };
        let version = String::from_utf8_lossy(&output.stdout);
        let version = if version.is_empty() {
            String::from_utf8_lossy(&output.stderr)
        } else {
            version
        };
        if supported_python(&version) {
            return Some(PathBuf::from(candidate));
        }
    }

    // `cargo run` should work in this project even when only Rust is active in the
    // shell: use the project's pinned Mise Python tool to create the build venv.
    let output = Command::new("mise")
        .args([
            "exec",
            "--",
            "python",
            "-c",
            "import sys; print(sys.executable)",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let executable = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if executable.is_empty() {
        None
    } else {
        Some(PathBuf::from(executable))
    }
}

fn bundle_id(manifest: &Path) -> String {
    let target = env::var("TARGET").unwrap_or_else(|_| "unknown-target".to_owned());
    let mut bytes =
        format!("{MODEL_REVISION}:{LAYA_VERSION}:{TORCH_VERSION}:{TRANSFORMERS_VERSION}:{SAFETENSORS_VERSION}:{HUB_VERSION}:{NUMPY_VERSION}:{PYINSTALLER_VERSION}:{target}").into_bytes();
    for file in [
        "python/laya_worker.py",
        "python/provision_laya.py",
        "python/package_laya.py",
    ] {
        if let Ok(source) = fs::read(manifest.join(file)) {
            bytes.extend(source);
        }
    }
    let mut a = 0xcbf29ce484222325_u64;
    let mut b = 0x84222325cbf29ce4_u64;
    for byte in bytes {
        a = (a ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        b = (b ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        b ^= a.rotate_left(17);
    }
    format!("{a:016x}{b:016x}")
}

fn bundle_is_valid(bundle: &Path) -> bool {
    #[cfg(windows)]
    {
        let _ = bundle;
        true
    }
    #[cfg(not(windows))]
    {
        Command::new("gzip")
            .arg("-t")
            .arg(bundle)
            .status()
            .is_ok_and(|status| status.success())
    }
}

fn supported_python(version: &str) -> bool {
    let Some(version) = version.split_whitespace().last() else {
        return false;
    };
    let mut parts = version
        .split('.')
        .filter_map(|part| part.parse::<u32>().ok());
    matches!((parts.next(), parts.next()), (Some(major), Some(minor)) if major == 3 && (10..=13).contains(&minor))
}
