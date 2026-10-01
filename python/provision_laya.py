"""Provision the pinned, CPU-capable Laya runtime and checkpoint for this app."""

import importlib.metadata
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys


MODEL_PATH = Path(sys.argv[1]).resolve()
LAYA_VERSION = os.environ["LAYA_VERSION"]
TORCH_VERSION = os.environ["TORCH_VERSION"]
TRANSFORMERS_VERSION = os.environ["TRANSFORMERS_VERSION"]
SAFETENSORS_VERSION = os.environ["SAFETENSORS_VERSION"]
HUB_VERSION = os.environ["HUB_VERSION"]
NUMPY_VERSION = os.environ["NUMPY_VERSION"]
MODEL_REVISION = os.environ["LAYA_MODEL_REVISION"]
PIP = [sys.executable, "-m", "pip"]


def run(args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, check=True)


PINNED_PACKAGES = {
    "laya": LAYA_VERSION,
    "torch": TORCH_VERSION,
    "transformers": TRANSFORMERS_VERSION,
    "safetensors": SAFETENSORS_VERSION,
    "huggingface-hub": HUB_VERSION,
    "numpy": NUMPY_VERSION,
}


def installed_runtime_matches():
    try:
        return all(importlib.metadata.version(name) == version for name, version in PINNED_PACKAGES.items())
    except importlib.metadata.PackageNotFoundError:
        return False


if not installed_runtime_matches():
    # Avoid CUDA wheel bundles on Linux; macOS uses PyPI's native CPU wheel.
    if platform.system() == "Linux":
        run(PIP + ["install", f"torch=={TORCH_VERSION}", "--index-url", "https://download.pytorch.org/whl/cpu"])
    else:
        run(PIP + ["install", f"torch=={TORCH_VERSION}"])
    run(
        PIP
        + [
            "install",
            f"transformers=={TRANSFORMERS_VERSION}",
            f"safetensors=={SAFETENSORS_VERSION}",
            f"huggingface_hub=={HUB_VERSION}",
            f"numpy=={NUMPY_VERSION}",
        ]
    )
    run(PIP + ["install", f"laya=={LAYA_VERSION}"])

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
required = [
    MODEL_PATH / "model.safetensors",
    MODEL_PATH / "rl_agent_config.json",
    MODEL_PATH / "encoder/config.json",
    MODEL_PATH / "tokenizer/tokenizer.json",
    MODEL_PATH / "tokenizer/tokenizer_config.json",
]
if not all(path.is_file() for path in required):
    from huggingface_hub import snapshot_download

    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="convaiinnovations/laya",
        revision=MODEL_REVISION,
        local_dir=str(MODEL_PATH),
        allow_patterns=[
            "model.safetensors",
            "rl_agent_config.json",
            "encoder/config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ],
    )

# Ensure the downloaded model files still match the pinned Hub commit metadata.
from huggingface_hub import model_info

model_info = model_info(
    "convaiinnovations/laya", revision=MODEL_REVISION, files_metadata=True
)
for relative_path in [
    "model.safetensors",
    "rl_agent_config.json",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
]:
    path = MODEL_PATH / relative_path
    sibling = next((entry for entry in model_info.siblings if entry.rfilename == relative_path), None)
    expected_size = getattr(sibling, "size", None) if sibling else None
    if expected_size is not None and path.stat().st_size != expected_size:
        raise RuntimeError(f"size mismatch for {path}: expected {expected_size}, got {path.stat().st_size}")
    lfs = getattr(sibling, "lfs", None) if sibling else None
    expected_hash = getattr(lfs, "sha256", None)
    if expected_hash:
        hasher = hashlib.sha256()
        with path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(8 * 1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for {path}; remove it and rebuild to download again")

if not all(path.is_file() for path in required):
    raise RuntimeError(f"Laya checkpoint is incomplete at {MODEL_PATH}")

print(f"Laya {LAYA_VERSION} ready; local checkpoint: {MODEL_PATH}", flush=True)
