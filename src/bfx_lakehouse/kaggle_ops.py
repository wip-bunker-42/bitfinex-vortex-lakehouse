"""Kaggle CLI wrappers for dataset versioning (CC-BY-NC-ND-4.0) and worker kernels."""

from __future__ import annotations

import importlib.resources
import inspect
import json
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import httpx

from bfx_lakehouse import liquidation_pages
from bfx_lakehouse.checkpoint import sha256_file
from bfx_lakehouse.chunks import ChunkSpec

DEFAULT_DATASET_OWNER = "aqwefijkl"
DEFAULT_DATASET_SLUG = "bitfinex-spot-margin-funding-vortex"
DEFAULT_DATASET_TITLE = "Bitfinex Spot, Margin & Funding Vortex (2021+)"
KAGGLE_DOWNLOAD_ENDPOINT = "https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset"
PUBLIC_VERSION_VISIBILITY_TIMEOUT = 600
WORKER_TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "kaggle_worker" / "worker_template.py"


class DatasetNotFound(FileNotFoundError):
    """Kaggle returned HTTP 404 for a dataset-status request."""


class DatasetStatusForbidden(PermissionError):
    """Kaggle returned HTTP 403 for a dataset-status lookup."""


class KaggleCommandError(subprocess.CalledProcessError):
    def __str__(self) -> str:
        diagnostic = str(self.stderr or self.stdout or "").strip()
        diagnostic = re.sub(r"\bKGAT_[A-Za-z0-9_-]+", "[redacted]", diagnostic)
        diagnostic = re.sub(r"(https?://[^\s?]+)\?\S+", r"\1?[redacted]", diagnostic)
        return f"{super().__str__()} {diagnostic[:600]}".strip()


def _authenticated_kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError(
            "Install the lakehouse with its Kaggle extra to verify ownership"
        ) from exc
    api = KaggleApi()
    api.authenticate()
    return api


def get_authenticated_kaggle_owner() -> str:
    """Read the account name associated with the active credential without printing it."""
    api = _authenticated_kaggle_api()
    return str(api.get_config_value(api.CONFIG_NAME_USER) or "")


def list_owned_dataset_versions(refs: set[str]) -> dict[str, int]:
    """Read current version hints for the requested private datasets in one paged listing."""
    api = _authenticated_kaggle_api()
    versions = {}
    page_size = 20
    for number in count(1):
        page = api.dataset_list_with_response(mine=True, page_size=page_size, page=number)
        versions.update({
            dataset.ref: dataset.current_version_number for dataset in page.datasets
            if dataset.ref in refs and dataset.current_version_number > 0
        })
        if len(page.datasets) < page_size or refs.issubset(versions):
            return versions
    raise AssertionError("Kaggle dataset pagination did not terminate")


def _command_http_status(exc: subprocess.CalledProcessError) -> int | None:
    diagnostic = f"{exc.stderr or ''}\n{exc.stdout or ''}"
    match = re.search(
        r"\b([45]\d\d)\s+(?:Client Error|Server Error|Not Found)\b|\((?:HTTP\s+)?([45]\d\d)\)",
        diagnostic, re.IGNORECASE,
    )
    return int(match.group(1) or match.group(2)) if match else None


def publication_was_rejected(exc: subprocess.CalledProcessError) -> bool:
    """Recognize provider rejections that cannot have created a dataset version."""
    return _command_http_status(exc) in {400, 401, 403, 413, 422}


def load_worker_template() -> str:
    """Load the standalone Kaggle worker template from packaged resources or repo path."""
    try:
        res = importlib.resources.files("bfx_lakehouse.kaggle_worker").joinpath(
            "worker_template.py"
        )
        return res.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return WORKER_TEMPLATE_PATH.read_text(encoding="utf-8")


def validate_kaggle_metadata(
    owner: str = DEFAULT_DATASET_OWNER,
    slug: str = DEFAULT_DATASET_SLUG,
    title: str = DEFAULT_DATASET_TITLE,
) -> None:
    """Validate Kaggle CLI dataset metadata limits before dispatching or staging."""
    if not owner.strip():
        raise ValueError("Kaggle dataset owner must not be empty")
    if len(slug) < 6 or len(slug) > 50:
        raise ValueError(f"Kaggle dataset slug must be between 6 and 50 chars (got {len(slug)})")
    if len(title) < 6 or len(title) > 50:
        raise ValueError(f"Kaggle dataset title must be between 6 and 50 chars (got {len(title)})")


def _run_cmd(cmd: list[str]) -> str:
    read_only = tuple(cmd[1:3]) in {
        ("datasets", "status"), ("datasets", "download"),
        ("kernels", "status"), ("kernels", "output"),
    }
    return _run_kaggle_operation(
        cmd, lambda: subprocess.run(cmd, check=True, capture_output=True, text=True).stdout,
        read_only=read_only,
    )


def _run_kaggle_operation(
    cmd: list[str], operation: Callable[[], str], *, read_only: bool,
    wait_for_public_version: bool = False,
) -> str:
    retry_factors = iter((1, 2, 4))
    visibility_delays = iter((5, 10, 20, 40) + (60,) * 8)
    visibility_deadline = time.monotonic() + PUBLIC_VERSION_VISIBILITY_TIMEOUT
    while True:
        try:
            return operation()
        except subprocess.CalledProcessError as exc:
            status = _command_http_status(exc)
            diagnostic = f"{exc.stderr or ''}\n{exc.stdout or ''}".lower()
            throttled = status == 429 or bool(re.search(
                r"too many requests|rate limit exceeded|rate limit reached", diagnostic,
            ))
            retryable = throttled or status in {408, 500, 502, 503, 504} or (
                status is None and any(message in diagnostic for message in (
                    "connection reset", "connection aborted", "read timed out",
                    "temporary failure", "remote end closed", "connection timed out",
                ))
            )
            awaiting_visibility = read_only and wait_for_public_version and status in {403, 404}
            backoff = None
            if awaiting_visibility:
                # A version can be ready for its owner before the anonymous endpoint serves it.
                backoff = next(visibility_delays, None)
            elif read_only and retryable:
                factor = next(retry_factors, None)
                if factor is not None:
                    backoff = (30 if throttled else 4) * factor
            if backoff is None:
                raise KaggleCommandError(exc.returncode, cmd, exc.stdout, exc.stderr) from None
            supplied = re.search(r"retry[- ]after\s*[:=]?\s*(\d+)", diagnostic)
            wait = int(supplied.group(1)) if supplied else 0
            delay = max(wait, backoff) + random.uniform(0, 3)
            if awaiting_visibility and time.monotonic() + delay >= visibility_deadline:
                raise KaggleCommandError(exc.returncode, cmd, exc.stdout, exc.stderr) from None
            print(
                f"[warn] Kaggle {cmd[1]} {cmd[2]} temporary failure "
                f"({status or 'transport'}). Retrying in {delay:.0f}s.",
                file=sys.stderr, flush=True,
            )
            time.sleep(delay)


def write_dataset_metadata(
    staging_dir: Path,
    owner: str = DEFAULT_DATASET_OWNER,
    slug: str = DEFAULT_DATASET_SLUG,
    title: str = DEFAULT_DATASET_TITLE,
    *,
    private: bool = False,
) -> Path:
    """Write Kaggle metadata. Private staging uses the same license metadata."""
    validate_kaggle_metadata(owner=owner, slug=slug, title=title)
    staging_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "title": title,
        "id": f"{owner}/{slug}",
        "licenses": [{"name": "CC-BY-NC-ND-4.0"}],
        "isPrivate": private,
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


def get_dataset_status_info(dataset_ref: str) -> dict:
    """Return Kaggle dataset status dict (`status` and optional `current_version_number`)."""
    try:
        out = _run_cmd(["kaggle", "datasets", "status", dataset_ref, "--format", "json"]).strip()
    except subprocess.CalledProcessError as exc:
        status = _command_http_status(exc)
        if status == 404:
            raise DatasetNotFound(dataset_ref) from exc
        if status == 403:
            raise DatasetStatusForbidden(
                f"Kaggle dataset status is forbidden for {dataset_ref}"
            ) from exc
        raise
    try:
        parsed = json.loads(out)
        if isinstance(parsed, dict):
            return {
                "status": str(parsed.get("status", "")).strip().lower(),
                "current_version_number": parsed.get("current_version_number"),
            }
    except json.JSONDecodeError:
        pass
    return {"status": out.lower(), "current_version_number": None}


def wait_for_dataset_ready(
    dataset_ref: str,
    expected_min_version: int | None = None,
    timeout_seconds: float = 900.0,
    poll_seconds: float = 10.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict:
    """Poll Kaggle until dataset ingestion finishes `ready` (and reached expected version)."""
    deadline = time.monotonic() + timeout_seconds
    last: dict = {}
    while True:
        try:
            last = get_dataset_status_info(dataset_ref)
        except (DatasetNotFound, DatasetStatusForbidden):
            if expected_min_version != 1:
                raise
            last = {}
        st = str(last.get("status", "")).lower()
        ver = last.get("current_version_number")
        if st in {"error", "invalid", "failed"}:
            raise RuntimeError(f"Kaggle dataset {dataset_ref} entered failure status: {last}")
        ver_ok = (
            expected_min_version is None
            or (ver is not None and int(ver) >= expected_min_version)
        )
        if st == "ready" and ver_ok:
            return last
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for Kaggle dataset {dataset_ref} readiness; last={last}"
            )
        sleeper(poll_seconds)


def download_dataset_file(dataset_ref: str, filename: str, dest_dir: Path) -> Path:
    """Download a single file from a public Kaggle dataset anonymously."""
    _download_public_dataset(dataset_ref, dest_dir / filename, filename=filename)
    return _resolve_dataset_file(filename, dest_dir)


def _download_public_dataset(
    dataset_ref: str, target: Path, *, filename: str | None = None,
) -> Path:
    owner, slug, *version = dataset_ref.split("/")
    if not owner or not slug or len(version) > 1 or (
        version and (not version[0].isdecimal() or int(version[0]) < 1)
    ):
        raise ValueError(f"Invalid Kaggle dataset reference: {dataset_ref}")
    payload: dict[str, str | int] = {"ownerSlug": owner, "datasetSlug": slug}
    if version:
        payload["datasetVersionNumber"] = int(version[0])
    if filename is not None:
        payload["fileName"] = filename
    operation = ["kaggle", "datasets", "download", dataset_ref]
    if filename is not None:
        operation.extend(["-f", filename])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.download")
    downloaded = target

    def fetch() -> str:
        nonlocal downloaded
        try:
            with httpx.Client(
                trust_env=False,
                follow_redirects=True,
                headers={"User-Agent": "bfx-lakehouse/0.1"},
                timeout=httpx.Timeout(60.0, connect=15.0),
            ) as client, client.stream(
                "POST", KAGGLE_DOWNLOAD_ENDPOINT, json=payload,
            ) as response:
                response.raise_for_status()
                downloaded = target
                if filename and response.url.path.endswith(f"/{filename}.zip"):
                    downloaded = target.with_name(f"{target.name}.zip")
                with temporary.open("wb") as output:
                    for block in response.iter_bytes(chunk_size=1024 * 1024):
                        output.write(block)
                temporary.replace(downloaded)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            retry_after = exc.response.headers.get("Retry-After", "")
            raise KaggleCommandError(
                1, operation, stderr=f"(HTTP {status}) Retry-After: {retry_after}",
            ) from None
        except httpx.RequestError:
            raise KaggleCommandError(
                1, operation, stderr="temporary failure during public dataset download",
            ) from None
        finally:
            temporary.unlink(missing_ok=True)
        return ""

    _run_kaggle_operation(operation, fetch, read_only=True, wait_for_public_version=bool(version))
    return downloaded


def download_checkpoint_file(dataset_ref: str, filename: str, dest_dir: Path) -> Path:
    """Download an exact private checkpoint file through the SDK's download endpoint."""
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    from requests import RequestException

    owner, slug, version = dataset_ref.split("/")
    request = ApiDownloadDatasetRequest()
    request.owner_slug = owner
    request.dataset_slug = slug
    request.dataset_version_number = int(version)
    request.file_name = filename
    cmd = ["kaggle", "datasets", "download", dataset_ref, "-f", filename]
    api = _authenticated_kaggle_api()
    dest_dir.mkdir(parents=True, exist_ok=True)
    temporary = dest_dir / f".{filename}.download"

    def fetch() -> str:
        try:
            with api.build_kaggle_client() as sdk:
                with sdk.datasets.dataset_api_client.download_dataset(request) as response:
                    response.raise_for_status()
                    name = filename
                    if urlsplit(response.url).path.endswith(f"/{filename}.zip"):
                        name = f"{filename}.zip"
                    with temporary.open("wb") as output:
                        for block in response.iter_content(chunk_size=1024 * 1024):
                            output.write(block)
                    temporary.replace(dest_dir / name)
        except RequestException as exc:
            if exc.response is None:
                diagnostic = "temporary failure during checkpoint download"
            else:
                status = exc.response.status_code
                retry_after = exc.response.headers.get("Retry-After", "")
                diagnostic = f"(HTTP {status}) Retry-After: {retry_after}"
            raise KaggleCommandError(1, cmd, stderr=diagnostic) from None
        finally:
            temporary.unlink(missing_ok=True)
        return ""

    _run_kaggle_operation(cmd, fetch, read_only=True)
    return _resolve_dataset_file(filename, dest_dir)


def _resolve_dataset_file(filename: str, dest_dir: Path) -> Path:
    direct = dest_dir / filename
    if direct.exists():
        return direct
    zipped = dest_dir / f"{filename}.zip"
    if zipped.exists():
        with zipfile.ZipFile(zipped) as zf:
            files = [member for member in zf.infolist() if not member.is_dir()]
            if len(files) != 1 or PurePosixPath(files[0].filename).name != filename:
                raise ValueError(f"Kaggle returned an unexpected wrapper archive for {filename}")
            with zf.open(files[0]) as source, direct.open("wb") as output:
                shutil.copyfileobj(source, output)
    if not direct.exists():
        raise FileNotFoundError(f"Expected downloaded Kaggle file missing: {direct}")
    return direct


def verify_remote_dataset_manifest(
    dataset_ref: str, expected_manifest: dict, tmp_dir: Path
) -> dict:
    """Verify an exact version's manifest and hash the actual partition payload."""
    remote = read_remote_dataset_manifest(dataset_ref, tmp_dir)
    if remote != expected_manifest:
        raise RuntimeError(f"Remote manifest mismatch for {dataset_ref}")
    expected = {name: meta["sha256"] for name, meta in expected_manifest["files"].items()}
    if not expected:
        raise RuntimeError(f"Remote dataset manifest lists no partitions: {dataset_ref}")
    with TemporaryDirectory(prefix="payload-", dir=tmp_dir) as tmp:
        root = Path(tmp)
        download_dataset_files(dataset_ref, root)
        actual = {
            path.relative_to(root).as_posix(): sha256_file(path)
            for path in root.rglob("*.vortex")
        }
        if actual != expected:
            missing = sorted(set(expected) - set(actual))
            mismatched = sorted(name for name in expected.keys() & actual.keys()
                                if expected[name] != actual[name])
            extra = sorted(set(actual) - set(expected))
            raise RuntimeError(
                f"Remote partition SHA256 verification failed for {dataset_ref}: "
                f"missing={missing[:5]}, mismatched={mismatched[:5]}, extra={extra[:5]}"
            )
    return remote


def read_remote_dataset_manifest(dataset_ref: str, tmp_dir: Path) -> dict:
    """Read manifest.json from the requested Kaggle dataset version in a fresh directory."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="manifest-", dir=tmp_dir) as tmp:
        path = download_dataset_file(dataset_ref, "manifest.json", Path(tmp))
        manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise RuntimeError(f"Invalid remote manifest for {dataset_ref}")
    return manifest


def dataset_exists(dataset_ref: str) -> bool:
    """Return True if the Kaggle dataset currently exists and is accessible."""
    try:
        get_dataset_status_info(dataset_ref)
    except DatasetNotFound:
        return False
    return True


def download_dataset_files(dataset_ref: str, dest_dir: Path) -> None:
    """Anonymously download and unzip a public Kaggle dataset into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="kaggle-archive-", dir=dest_dir) as tmp:
        archive_path = _download_public_dataset(dataset_ref, Path(tmp) / "dataset.zip")
        _extract_dataset_archive(archive_path, dest_dir)
    data_archive = dest_dir / "data.zip"
    if data_archive.is_file():
        _extract_dataset_archive(data_archive, dest_dir / "data")
        data_archive.unlink()


def _extract_dataset_archive(archive_path: Path, dest_dir: Path) -> None:
    seen: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            relative = PurePosixPath(member.filename)
            if (
                relative.is_absolute() or ".." in relative.parts
                or "\\" in member.filename or ":" in member.filename
            ):
                raise ValueError(f"Invalid dataset archive path: {member.filename}")
            if member.is_dir():
                continue
            name = relative.as_posix()
            if name.casefold() in seen:
                raise ValueError(f"Duplicate dataset archive file: {name}")
            seen.add(name.casefold())
            target = dest_dir.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def publish_dataset_version(
    staging_dir: Path,
    message: str,
    create_if_missing: bool = False,
) -> None:
    """Create or version a Kaggle dataset preserving subdirectories (-r zip) and old versions."""
    if create_if_missing:
        metadata = json.loads(
            (staging_dir / "dataset-metadata.json").read_text(encoding="utf-8")
        )
        cmd = [
            "kaggle",
            "datasets",
            "create",
            "-p",
            str(staging_dir),
            "-t",
            "-r",
            "zip",
            "-q",
        ]
        if metadata.get("isPrivate") is not True:
            cmd.append("--public")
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
    *,
    attempt_id: str | None = None,
) -> Path:
    """Generate a self-contained Kaggle CPU worker bundle for slot `bfx-vortex-worker-{slot}`."""
    bundle_dir = out_dir / f"kaggle_slot_{slot_index}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    slug = f"bfx-vortex-worker-{slot_index}"
    kernel_meta = {
        "id": f"{owner}/{slug}",
        # Kaggle derives a new kernel's actual URL from its title.
        "title": f"Bfx Vortex Worker {slot_index}",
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

    template_src = load_worker_template()
    template_src = template_src.replace(
        "from bfx_lakehouse.liquidation_pages import LiquidationPages",
        inspect.getsource(liquidation_pages),
    )
    if attempt_id is not None:
        template_src = template_src.replace('"__ATTEMPT_ID__"', repr(attempt_id))
    payload_str = json.dumps([c.to_dict() for c in chunks], separators=(",", ":"))
    rendered = template_src.replace('"__CHUNKS_JSON__"', repr(payload_str))
    (bundle_dir / "worker.py").write_text(rendered, encoding="utf-8")
    return bundle_dir


def push_kernel(bundle_dir: Path, timeout_seconds: int = 1800) -> str:
    """Push a Kaggle worker script bundle and trigger remote CPU execution."""
    return _run_cmd(
        ["kaggle", "kernels", "push", "-p", str(bundle_dir), "-t", str(timeout_seconds)]
    )


def push_kernel_versioned(bundle_dir: Path, timeout_seconds: int = 1800) -> int | None:
    """Push a Kaggle kernel bundle and parse its assigned version number if present."""
    out = push_kernel(bundle_dir, timeout_seconds=timeout_seconds)
    m = re.search(r"Kernel version\s+(\d+)\s+successfully", out, re.IGNORECASE)
    return int(m.group(1)) if m else None


def get_kernel_status(kernel_ref: str) -> str:
    """Return normalized lowercase Kaggle kernel status string (e.g. 'running', 'complete')."""
    out = _run_cmd(["kaggle", "kernels", "status", kernel_ref])
    match = re.search(r'has status "([^"]+)"', out)
    return (match.group(1) if match else out.strip()).split(".")[-1].lower()


@dataclass(frozen=True, slots=True)
class KernelRun:
    version: int
    status: str
    source: str


def get_latest_kernel_run(kernel_ref: str) -> KernelRun | None:
    """Read the latest kernel source and its exact run version via Kaggle's SDK."""
    try:
        from kagglesdk.kernels.types.kernels_api_service import (
            ApiGetKernelRequest,
            ApiGetKernelSessionStatusRequest,
        )
        from requests import HTTPError
    except ImportError as exc:
        raise RuntimeError("Install Kaggle in the coordinator's Python environment") from exc

    owner, slug = kernel_ref.split("/")
    request = ApiGetKernelRequest()
    request.user_name = owner
    request.kernel_slug = slug
    api = _authenticated_kaggle_api()
    with api.build_kaggle_client() as kaggle:
        kernels = kaggle.kernels.kernels_api_client
        try:
            result = kernels.get_kernel(request)
        except HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None
            raise
        if (
            result.metadata is None or result.blob is None
            or not result.metadata.current_version_number
        ):
            raise RuntimeError(f"Kaggle did not return the version and source for {kernel_ref}")
        version = result.metadata.current_version_number
        status_request = ApiGetKernelSessionStatusRequest()
        status_request.user_name = owner
        status_request.kernel_slug = slug
        status_request.version_label = f"v{version}"
        status = kernels.get_kernel_session_status(status_request).status
    return KernelRun(version, getattr(status, "name", str(status)).lower(), result.blob.source)


def download_kernel_output(
    kernel_ref: str, dest_dir: Path, version: int | None = None
) -> list[Path]:
    """Download completed Kaggle kernel outputs (optionally pinned to a run version)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_ref = f"{kernel_ref}/{version}" if version is not None else kernel_ref
    cmd = [
        "kaggle", "kernels", "output", target_ref, "-p", str(dest_dir), "-o", "-q",
        "--page-size", "200",
    ]
    token = None
    seen: set[str] = set()
    while True:
        out = _run_cmd(cmd if token is None else [*cmd, "--page-token", token])
        match = re.search(r"^Next page token:\s+(\S+)\s*$", out, re.MULTILINE)
        if not match:
            break
        token = match.group(1)
        if token in seen:
            raise RuntimeError(f"Kaggle repeated an output page token for {target_ref}")
        seen.add(token)
    return sorted(dest_dir.iterdir())
