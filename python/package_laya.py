"""Freeze the Laya worker and tar its native Python runtime with the checkpoint."""

import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen


worker_source = Path(sys.argv[1]).resolve()
model_dir = Path(sys.argv[2]).resolve()
out_dir = Path(sys.argv[3]).resolve()
work_dir = out_dir / "laya-freeze-work"
dist_dir = out_dir / "laya-freeze-dist"
stage_dir = out_dir / "laya-bundle-stage"
exe_name = "laya-worker.exe" if os.name == "nt" else "laya-worker"


def run(args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, check=True)


for path in (work_dir, dist_dir, stage_dir):
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)

run([sys.executable, "-m", "pip", "install", f"pyinstaller=={os.environ['PYINSTALLER_VERSION']}"])

# PyInstaller follows the active platform's wheel choices. CPU-only PyTorch keeps
# Linux packages portable rather than embedding a large CUDA runtime.
run(
    [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "laya-worker",
        "--collect-all",
        "laya",
        "--collect-all",
        "torch",
        "--collect-all",
        "transformers",
        "--collect-all",
        "tokenizers",
        "--collect-all",
        "safetensors",
        "--collect-all",
        "huggingface_hub",
        "--collect-all",
        "numpy",
        "--collect-all",
        "regex",
        "--collect-all",
        "yaml",
        "--collect-all",
        "packaging",
        "--copy-metadata",
        "laya",
        "--copy-metadata",
        "torch",
        "--copy-metadata",
        "transformers",
        "--copy-metadata",
        "huggingface-hub",
        str(worker_source),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
    ]
)

worker_dir = dist_dir / "laya-worker"
for path in (worker_dir,):
    if not path.exists():
        raise RuntimeError(f"PyInstaller did not create {path}")

# Keep the build artifact independent from the source checkout and Python venv.
runtime_dir = stage_dir / "runtime"
runtime_dir.mkdir()
shutil.copytree(worker_dir, runtime_dir / "laya-worker", dirs_exist_ok=True)
shutil.copytree(
    model_dir,
    stage_dir / "model",
    dirs_exist_ok=True,
    ignore=shutil.ignore_patterns(".cache"),
)

licenses_dir = stage_dir / "licenses"
licenses_dir.mkdir()
for distribution in importlib.metadata.distributions():
    name = distribution.metadata.get("Name", "unknown").replace("/", "_")
    for entry in distribution.files or ():
        filename = Path(str(entry)).name
        if "license" in filename.lower() or "notice" in filename.lower() or filename.upper() == "COPYING":
            source = Path(distribution.locate_file(entry))
            if source.is_file():
                destination = licenses_dir / name / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(source, destination)
                except OSError:
                    pass

with urlopen("https://raw.githubusercontent.com/NandhaKishorM/laya/main/LICENSE") as response:
    (stage_dir / "LAYA-LICENSE.txt").write_bytes(response.read())

bundle_path = out_dir / "laya-bundle.tar.gz"
if bundle_path.exists():
    bundle_path.unlink()
with tarfile.open(bundle_path, "w:gz", compresslevel=1) as bundle:
    bundle.add(stage_dir, arcname=".")

shutil.copy2(worker_dir / exe_name, out_dir / exe_name)
print(f"Standalone Laya runtime and checkpoint packaged at {bundle_path} ({bundle_path.stat().st_size:,} bytes)", flush=True)
