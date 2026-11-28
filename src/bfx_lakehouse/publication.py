"""Verify Kaggle publication before advancing the repository watermark."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from bfx_lakehouse.checkpoint import download_release_asset_matches, upload_checkpoint_files
from bfx_lakehouse.kaggle_ops import (
    DatasetNotFound,
    DatasetStatusForbidden,
    get_authenticated_kaggle_owner,
    get_dataset_status_info,
    publication_was_rejected,
    publish_dataset_version,
    read_remote_dataset_manifest,
    verify_remote_dataset_manifest,
    wait_for_dataset_ready,
)

if TYPE_CHECKING:
    from bfx_lakehouse.kaggle_checkpoint_store import KaggleCheckpointStore


def _digest(data: dict | None) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PublicationJournal:
    directory: Path
    dataset_ref: str
    repo: str | None = None
    release_tag: str = "checkpoints-v1"
    store: KaggleCheckpointStore | None = None

    def _fetch(self, pattern: str) -> None:
        if self.store:
            self.store.restore(self.directory, pattern)
        elif self.repo:
            download_release_asset_matches(self.repo, self.release_tag, self.directory, pattern)

    def _prefix(self, version: int) -> str:
        dataset = hashlib.sha256(self.dataset_ref.encode("utf-8")).hexdigest()[:16]
        return f"publish-{dataset}-v{version}"

    def path(self, version: int, manifest: dict) -> Path:
        return self.directory / f"{self._prefix(version)}-{_digest(manifest)}.json"

    def _write(self, path: Path, receipt: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fetch(path.name)
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != receipt:
                raise RuntimeError(f"Conflicting publication journal entry: {path.name}")
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt), encoding="utf-8")
        tmp.replace(path)
        if self.store or self.repo:
            try:
                if self.store:
                    self.store.put({path.name: path})
                else:
                    upload_checkpoint_files(self.repo, self.release_tag, [path])
            except Exception:
                path.unlink(missing_ok=True)
                raise

    def record(self, baseline: dict | None, candidate: dict, version: int) -> None:
        self._write(self.path(version, candidate), {
            "prior": _digest(baseline), "candidate": _digest(candidate), "protocol": 2,
        })

    def begin(self, baseline: dict | None, candidate: dict, version: int) -> str:
        attempt = uuid4().hex
        marker = self.directory / f"{self._prefix(version)}-attempt-{attempt}.json"
        self._write(marker, {"prior": _digest(baseline), "candidate": _digest(candidate)})
        return attempt

    def reject(self, version: int, attempt: str) -> None:
        marker = self.directory / f"{self._prefix(version)}-rejected-{attempt}.json"
        self._write(marker, {"rejected": attempt})

    def pending(self, baseline: dict | None, version: int) -> bool:
        prefix = self._prefix(version)
        pattern = f"{prefix}-*.json"
        self._fetch(pattern)
        prior = _digest(baseline)
        for path in self.directory.glob(pattern):
            suffix = path.stem.removeprefix(f"{prefix}-")
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if receipt.get("prior") != prior:
                continue
            if suffix.startswith("attempt-"):
                attempt = suffix.removeprefix("attempt-")
                rejected = self.directory / f"{prefix}-rejected-{attempt}.json"
                if not rejected.exists():
                    return True
            elif "protocol" not in receipt:
                # The old journal was written immediately before submission.
                return True
        return False

    def matches(self, baseline: dict | None, published: dict, version: int) -> bool:
        path = self.path(version, published)
        self._fetch(path.name)
        if not path.is_file():
            return False
        receipt = json.loads(path.read_text(encoding="utf-8"))
        return receipt.get("prior") == _digest(baseline) and (
            receipt.get("candidate") == _digest(published)
        )


def current_dataset_version(dataset_ref: str, *, allow_create: bool = False) -> int | None:
    try:
        status = get_dataset_status_info(dataset_ref)
    except DatasetNotFound:
        return None
    except DatasetStatusForbidden:
        if not allow_create or (
            get_authenticated_kaggle_owner().casefold() != dataset_ref.split("/", 1)[0].casefold()
        ):
            raise
        # Kaggle masks unknown slugs with 403. An authenticated owner may attempt the
        # provider's create-only operation, which rejects any collision with an existing slug.
        return None
    if status["status"] != "ready":
        status = wait_for_dataset_ready(dataset_ref)
    version = status.get("current_version_number")
    if version is None or int(version) < 1:
        raise RuntimeError(f"Kaggle returned no current version number for {dataset_ref}")
    return int(version)


def reconcile_publication(
    journal: PublicationJournal, baseline: dict | None, current_version: int
) -> dict | None:
    remote = read_remote_dataset_manifest(
        f"{journal.dataset_ref}/{current_version}", journal.directory
    )
    if remote == baseline:
        return recover_pending_publication(journal, baseline, current_version)
    return _verify_journaled_publication(journal, baseline, current_version, remote)


def _verify_journaled_publication(
    journal: PublicationJournal, baseline: dict | None, version: int, remote: dict,
) -> dict:
    prior_end = int(baseline["target_end_ms"]) if baseline else -1
    if (
        int(remote["target_end_ms"]) <= prior_end
        or not journal.matches(baseline, remote, version)
    ):
        raise RuntimeError(
            "Kaggle differs from the repository baseline and no matching publication journal "
            "permits recovery"
        )
    return verify_remote_dataset_manifest(
        f"{journal.dataset_ref}/{version}", remote, journal.directory
    )


def _wait_for_exact_version(journal: PublicationJournal, version: int) -> None:
    ready = wait_for_dataset_ready(journal.dataset_ref, expected_min_version=version)
    if int(ready["current_version_number"]) != version:
        raise RuntimeError(
            f"Expected Kaggle version {version}, got {ready['current_version_number']}"
        )


def recover_pending_publication(
    journal: PublicationJournal, baseline: dict | None, current_version: int | None,
) -> dict | None:
    version = (current_version or 0) + 1
    if not journal.pending(baseline, version):
        return None
    try:
        _wait_for_exact_version(journal, version)
    except TimeoutError as exc:
        raise RuntimeError(
            f"Kaggle submission of version {version} is still unconfirmed; "
            "the existing submission remains in the journal"
        ) from exc
    ref = f"{journal.dataset_ref}/{version}"
    remote = read_remote_dataset_manifest(ref, journal.directory)
    return _verify_journaled_publication(journal, baseline, version, remote)


def publish_verified(
    journal: PublicationJournal,
    staging: Path,
    baseline: dict | None,
    candidate: dict,
    current_version: int | None,
) -> dict:
    if baseline is None and current_version is not None:
        raise RuntimeError("Initial backfill is create-only and the Kaggle dataset already exists")
    if baseline is not None and (
        current_version is None or candidate["target_end_ms"] <= baseline["target_end_ms"]
    ):
        raise RuntimeError("Publication requires an existing baseline and an advancing watermark")
    version = (current_version or 0) + 1
    recovered = recover_pending_publication(journal, baseline, current_version)
    if recovered is not None:
        return recovered
    journal.record(baseline, candidate, version)
    attempt = journal.begin(baseline, candidate, version)
    try:
        publish_dataset_version(
            staging,
            message=f"Publish {candidate['version_label']} through {candidate['target_end_ms']}",
            create_if_missing=current_version is None,
        )
    except subprocess.CalledProcessError as exc:
        if publication_was_rejected(exc):
            journal.reject(version, attempt)
        raise
    _wait_for_exact_version(journal, version)
    return verify_remote_dataset_manifest(
        f"{journal.dataset_ref}/{version}", candidate, journal.directory
    )


def write_verified_state(manifest_path: Path, state_path: Path, manifest: dict) -> None:
    end_ms = int(manifest["target_end_ms"])
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state.update(
        last_successful_sync_ms=end_ms,
        last_successful_sync_utc=dt.datetime.fromtimestamp(end_ms / 1000, dt.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        last_version_label=manifest["version_label"],
    )
    for path, data in ((manifest_path, manifest), (state_path, state)):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)
