"""Kaggle CLI wrappers for dataset versioning (CC-BY-NC-ND-4.0) and worker kernels."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from bfx_lakehouse.chunks import ChunkSpec

DEFAULT_DATASET_OWNER = "aqwefijkl"
DEFAULT_DATASET_SLUG = "bitfinex-spot-margin-funding-vortex"
DEFAULT_DATASET_TITLE = "Bitfinex Spot, Margin & Funding Vortex Dataset (2021-Present)"
WORKER_TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "kaggle_worker" / "worker_template.py"


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return proc.stdout


def write_dataset_metadata(
    staging_dir: Path,
    owner: str = DEFAULT_DATASET_OWNER,
    slug: str = DEFAULT_DATASET_SLUG,
    title: str = DEFAULT_DATASET_TITLE,
) -> Path:
    """Write Kaggle dataset-metadata.json configured as public CC-BY-NC-ND-4.0."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "title": title,
        "id": f"{owner}/{slug}",
        "licenses": [{"name": "CC-BY-NC-ND-4.0"}],
        "isPrivate": False,
        "keywords": [
            "cryptocurrency",
            "bitfinex",
            "algorithmic-trading",
            "margin-funding",
            "liquidations",
            "vortex",
            "time-series",
        ],
    }
    out = staging_dir / "dataset-metadata.json"
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def dataset_exists(dataset_ref: str) -> bool:
    """Return True if the Kaggle dataset currently exists and is accessible."""
    proc = subprocess.run(
        ["kaggle", "datasets", "status", dataset_ref],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def download_dataset_files(dataset_ref: str, dest_dir: Path) -> None:
    """Download and unzip existing Kaggle dataset contents into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    _run_cmd(["kaggle", "datasets", "download", dataset_ref, "-p", str(dest_dir), "--unzip", "-q"])


def publish_dataset_version(
    staging_dir: Path,
    message: str,
    create_if_missing: bool = False,
) -> None:
    """Create or version a Kaggle dataset preserving subdirectories (-r zip) and old versions."""
    if create_if_missing:
        cmd = [
            "kaggle",
            "datasets",
            "create",
            "-p",
            str(staging_dir),
            "-u",
            "-t",
            "-r",
            "zip",
            "-q",
        ]
    else:
        cmd = [
            "kaggle",
            "datasets",
            "version",
            "-p",
            str(staging_dir),
            "-m",
            message,
            "-t",
            "-r",
            "zip",
            "-q",
        ]
    _run_cmd(cmd)


def build_kaggle_kernel_bundle(
    slot_index: int,
    chunks: list[ChunkSpec],
    out_dir: Path,
    owner: str = DEFAULT_DATASET_OWNER,
) -> Path:
    """Generate a self-contained Kaggle CPU worker bundle for slot `bfx-vortex-worker-{slot}`."""
    bundle_dir = out_dir / f"kaggle_slot_{slot_index}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    slug = f"bfx-vortex-worker-{slot_index}"
    kernel_meta = {
        "id": f"{owner}/{slug}",
        "title": f"Bitfinex Vortex Worker {slot_index}",
        "code_file": "worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (bundle_dir / "kernel-metadata.json").write_text(
        json.dumps(kernel_meta, indent=2), encoding="utf-8"
    )

    template_src = WORKER_TEMPLATE_PATH.read_text(encoding="utf-8")
    payload_str = json.dumps([c.to_dict() for c in chunks], separators=(",", ":"))
    rendered = template_src.replace('"__CHUNKS_JSON__"', repr(payload_str))
    (bundle_dir / "worker.py").write_text(rendered, encoding="utf-8")
    return bundle_dir


def push_kernel(bundle_dir: Path, timeout_seconds: int = 1800) -> str:
    """Push a Kaggle worker script bundle and trigger remote CPU execution."""
    return _run_cmd(
        ["kaggle", "kernels", "push", "-p", str(bundle_dir), "-t", str(timeout_seconds)]
    )


def get_kernel_status(kernel_ref: str) -> str:
    """Return normalized lowercase Kaggle kernel status string (e.g. 'running', 'complete')."""
    out = _run_cmd(["kaggle", "kernels", "status", kernel_ref])
    return out.strip().lower()


def download_kernel_output(kernel_ref: str, dest_dir: Path) -> list[Path]:
    """Download completed Kaggle kernel outputs into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    _run_cmd(["kaggle", "kernels", "output", kernel_ref, "-p", str(dest_dir), "-o", "-q"])
    return sorted(dest_dir.iterdir())
