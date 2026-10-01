# Local Decisions

A local-only Actix Web service for structured decisions from text. It provides a JSON API for support routing, sentiment, urgency, and matching text to your own options. The standalone executable embeds the open-source Laya inference runtime and model.

Requests are processed on-device and are not sent to an external service.

## Run

```sh
mise run dev
```

The server listens on all interfaces at port `8080` by default; set `PORT` to change it. The first build downloads and packages the pinned Laya model and its CPU inference runtime (multiple GB); builds after that reuse the local package. The resulting app executable extracts the embedded runtime and weights to the user's cache on first launch; running the executable needs neither Python nor network access. Allow several GB of free disk space for the first build and compiled executable.

The executable is standalone for the build target OS and architecture; produce separate binaries for other platforms. Mise selects stable Rust and Python for the build environment. You can also run `cargo run` directly if Python 3.10–3.13 is installed.

## Deploy with Once

The repository includes a Dockerfile suitable for Once/container deployment. The model provisioning is isolated in a Docker layer before app sources are copied, so code-only changes reuse the cached model download when the builder retains its layer cache. A cold build or cleared cache downloads the multi-GB model and runtime again. At runtime, the embedded runtime/model bundle is extracted under `LAYA_CACHE_DIR` when set; mount a persistent volume there to reuse the extraction across container restarts. The application stores versioned bundles under this directory, so old and new bundle versions can coexist. If unset, the platform's normal user cache directory is used. Build the image on a native Linux target. The container listens on `0.0.0.0` and uses `PORT` when provided (default `8080`); `/health` is available for health checks.

For example, configure `LAYA_CACHE_DIR=/data/cache` and mount persistent storage at `/data/cache` in Once.

## Build details

`build.rs` provisions a private Python environment, installs pinned Laya and CPU PyTorch dependencies, downloads the English checkpoint at a pinned Hugging Face revision, freezes the worker with PyInstaller, and embeds the resulting runtime and weights in the Rust executable. `.venv/` and `.models/` are build caches and are not needed to run the executable. The model is Apache-2.0 licensed; see `THIRD-PARTY-LICENSES.md`.

For Rust-only checks without downloading the runtime, set `LAYA_SKIP_BUNDLE=1` for `cargo check`. Such a compile-only build intentionally cannot run the service.

To adapt model behavior to your domain and package a fine-tuned checkpoint, see the [fine-tuning guide](docs/fine-tuning.md). Training is a separate GPU workflow; this service packages a checkpoint for local inference.

For a small CPU example, run `mise run finetune`. It prepares the pinned base-model build environment, trains the decision heads on a small subset of `LocalLLaMA/typed-decisions`, and writes a separate checkpoint to `.models/laya-finetuned/`. The first run downloads the same multi-GB runtime/model described above. Adjust the constants in `python/finetune.py` to change the sample size, epochs, learning rate, or output directory. This is a starting point, not a replacement for held-out evaluation and calibration.

## API

`POST /v1/decide`

```json
{
  "input": "I was charged twice for my subscription",
  "decision": "support_route"
}
```

Supported decisions are `support_route`, `sentiment`, `urgency`, and `classify`. The decision defaults to `support_route`.

For a custom choice list, send `options`:

```json
{
  "input": "The app crashes whenever I open settings",
  "decision": "classify",
  "options": ["billing", "technical", "account"]
}
```

Responses contain the selected `value`, `confidence`, an `explanation`, `local: true`, and `engine: "laya"`. `GET /health` returns the local health status and active engine.

Example request using curl:

```sh
curl -s http://127.0.0.1:8080/v1/decide \
  -H 'content-type: application/json' \
  -d '{"input":"I need a refund for my invoice","decision":"support_route"}'
```
