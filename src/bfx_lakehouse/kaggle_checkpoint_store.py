"""Private Kaggle dataset versions containing changes to a checkpoint store."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import RLock
from zipfile import ZIP_STORED, ZipFile

from bfx_lakehouse.checkpoint import sha256_file
from bfx_lakehouse.kaggle_ops import (
    _command_http_status,
    download_checkpoint_file,
    publish_dataset_version,
    validate_kaggle_metadata,
    wait_for_dataset_ready,
    write_dataset_metadata,
)
from bfx_lakehouse.publication import current_dataset_version

INDEX_NAME = "checkpoint-index.json"
# Kaggle expands uploaded .zip files during dataset ingestion.
BATCH_NAME = "checkpoint.batch"


def _validate_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", name) or any(
        part in {".", ".."} for part in name.split("/")
    ):
        raise ValueError(f"Unsafe checkpoint path: {name}")


class KaggleCheckpointStore:
    """Append batches to a private, single-writer dataset and read their exact versions."""

    def __init__(self, dataset_ref: str) -> None:
        self.owner, self.slug = dataset_ref.split("/", 1)
        validate_kaggle_metadata(owner=self.owner, slug=self.slug)
        self.ref = dataset_ref
        self.version = 0
        self.files: dict[str, tuple[int, str]] = {}
        self.receipts: dict[str, str] = {}
        self._lock = RLock()

    def _read_index(self, version: int) -> tuple[dict[str, tuple[int, str]], dict[str, str]]:
        with TemporaryDirectory(prefix="bfx-kaggle-index-") as temp:
            index = download_checkpoint_file(f"{self.ref}/{version}", INDEX_NAME, Path(temp))
            payload = json.loads(index.read_bytes())
        if payload.get("version") != version or not isinstance(payload.get("files"), dict):
            raise ValueError(f"Invalid checkpoint index for {self.ref}/{version}")
        files = {}
        for name, entry in payload["files"].items():
            _validate_name(name)
            if (
                not isinstance(entry, list) or len(entry) != 2 or type(entry[0]) is not int
                or not 1 <= entry[0] <= version or not isinstance(entry[1], str)
                or not re.fullmatch(r"[a-f0-9]{64}", entry[1])
            ):
                raise ValueError(f"Invalid checkpoint entry: {name}")
            files[name] = tuple(entry)
        receipts = payload.get("receipts", {})
        if not isinstance(receipts, dict) or any(
            not isinstance(body, str) or name not in files or
            hashlib.sha256(body.encode("utf-8")).hexdigest() != files[name][1]
            for name, body in receipts.items()
        ):
            raise ValueError(f"Invalid checkpoint receipt index for {self.ref}/{version}")
        return files, receipts

    def refresh(self, listed_version: int | None = None) -> None:
        """Update from an exact version. Listing hints may lag the verified index."""
        with self._lock:
            if listed_version is None:
                version = current_dataset_version(self.ref, allow_create=True) or 0
                if version < self.version:
                    raise RuntimeError(f"Kaggle checkpoint version went backwards for {self.ref}")
            else:
                version = listed_version
            if version > self.version:
                self.files, self.receipts = self._read_index(version)
                self.version = version

    def put(self, files: dict[str, Path]) -> int:
        for name in files:
            _validate_name(name)
        with self._lock:
            self.refresh()
            version = self.version + 1
            changes = {}
            for name, path in sorted(files.items()):
                digest = sha256_file(path)
                if name not in self.files or self.files[name][1] != digest:
                    changes[name] = version, digest
            if not changes:
                return self.version

            updated = self.files | changes
            receipts = self.receipts | {
                name: files[name].read_bytes().decode("utf-8")
                for name in changes if name.endswith(".meta.json")
            }
            with TemporaryDirectory(prefix="bfx-kaggle-batch-") as temp:
                staging = Path(temp)
                write_dataset_metadata(
                    staging, owner=self.owner, slug=self.slug,
                    title=f"Bitfinex checkpoint {self.slug}"[:50], private=True,
                )
                (staging / INDEX_NAME).write_text(
                    json.dumps(
                        {"version": version, "files": updated, "receipts": receipts},
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                with ZipFile(staging / BATCH_NAME, "w", compression=ZIP_STORED) as archive:
                    for name in changes:
                        archive.write(files[name], name)
                for attempt in range(3):
                    try:
                        publish_dataset_version(
                            staging, f"Checkpoint batch {version}", create_if_missing=version == 1
                        )
                        break
                    except subprocess.CalledProcessError as exc:
                        if _command_http_status(exc) != 429 or attempt == 2:
                            raise
                        delay = 30 * 2**attempt + random.uniform(0, 3)
                        print(
                            f"[warn] Kaggle limited checkpoint uploads. Retrying in {delay:.0f}s.",
                            file=sys.stderr, flush=True,
                        )
                        time.sleep(delay)
                        self.refresh()
                        if self.version >= version:
                            if self.version == version and (self.files, self.receipts) == (
                                updated, receipts,
                            ):
                                return version
                            raise RuntimeError(
                                f"Concurrent checkpoint write detected for {self.ref}"
                            ) from exc
            ready = wait_for_dataset_ready(self.ref, expected_min_version=version)
            if int(ready["current_version_number"]) != version or (
                self._read_index(version) != (updated, receipts)
            ):
                raise RuntimeError(
                    f"Kaggle published an unexpected checkpoint index for {self.ref}"
                )
            self.files, self.receipts, self.version = updated, receipts, version
            return version

    def restore(
        self, dest: Path, pattern: str = "*", *, names: set[str] | None = None,
        pinned_version: int | None = None,
    ) -> set[str]:
        with self._lock:
            if pinned_version is None:
                self.refresh()
                files = self.files
            else:
                if pinned_version < 1:
                    raise ValueError("A pinned Kaggle checkpoint version must be positive")
                files = self.files
                if pinned_version != self.version:
                    files, _ = self._read_index(pinned_version)
            selected = set(files) if names is None else files.keys() & names
            selected = {name for name in selected if fnmatch.fnmatchcase(name, pattern)}
            versions: dict[int, list[tuple[str, str]]] = defaultdict(list)
            for name in sorted(selected):
                version, digest = files[name]
                target = dest.joinpath(*PurePosixPath(name).parts)
                if not target.is_file() or sha256_file(target) != digest:
                    versions[version].append((name, digest))
            for version, entries in sorted(versions.items()):
                with TemporaryDirectory(prefix="bfx-kaggle-restore-") as temp:
                    archive_path = download_checkpoint_file(
                        f"{self.ref}/{version}", BATCH_NAME, Path(temp)
                    )
                    with ZipFile(archive_path) as archive:
                        for name, digest in entries:
                            target = dest.joinpath(*PurePosixPath(name).parts)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            tmp = target.with_name(f".{target.name}.download")
                            try:
                                with archive.open(name) as source, tmp.open("wb") as output:
                                    shutil.copyfileobj(source, output)
                                if sha256_file(tmp) != digest:
                                    raise ValueError(
                                        f"Checkpoint failed SHA-256 verification: {name}"
                                    )
                                tmp.replace(target)
                            finally:
                                tmp.unlink(missing_ok=True)
            return selected
