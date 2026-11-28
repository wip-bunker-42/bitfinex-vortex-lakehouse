"""Durable, generational incremental page checkpoints for a fixed sync window."""

from __future__ import annotations

import gzip
import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from bfx_lakehouse.checkpoint import (
    download_public_release_matches,
    download_release_asset_matches,
    ensure_named_release,
    upload_checkpoint_files,
)
from bfx_lakehouse.chunks import ChunkSpec

if TYPE_CHECKING:
    from bfx_lakehouse.kaggle_checkpoint_store import KaggleCheckpointStore

PAGES_PER_RELEASE = 500
SERIES_PER_GROUP = 8
PAGES_PER_GROUPED_SERIES = 100
KAGGLE_BATCH_FILES = 40


@dataclass(frozen=True, slots=True)
class PagePosition:
    generation: int
    next_page: int
    row_count: int


class SyncCheckpoints:
    def __init__(
        self, root: Path, baseline: dict, repo: str | None = None, dataset_ref: str = "",
        *, store: KaggleCheckpointStore | None = None,
    ) -> None:
        if store and repo:
            raise ValueError("Choose one incremental checkpoint backend")
        canonical = json.dumps([dataset_ref, baseline], sort_keys=True, separators=(",", ":"))
        scope = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        self.tag = f"sync-checkpoints-{scope}"
        self.directory = root / self.tag
        self.repo = repo
        self.store = store
        self._pending: dict[str, Path] = {}
        self._positions: dict[str, PagePosition] = {}
        self._created_tags: set[str] = set()
        self._downloaded: set[tuple[str, str]] = set()
        self._release_lock = threading.RLock()
        self._groups: dict[str, int] = {}

    def register_chunks(self, chunks: list[ChunkSpec]) -> None:
        """Share each page release across up to eight series, at most 800 assets."""
        self._groups = {
            cid: index // SERIES_PER_GROUP
            for index, cid in enumerate(sorted({chunk.chunk_id for chunk in chunks}))
        }

    def _prefetch(self, tag: str, path: Path, pattern: str) -> None:
        if self.repo:
            with self._release_lock:
                key = (tag, pattern)
                if key not in self._downloaded:
                    download_public_release_matches(self.repo, tag, path, pattern)
                    self._downloaded.add(key)

    def _store(self, path: Path, data: bytes, tag: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        if self.store:
            with self._release_lock:
                name = path.relative_to(self.directory.parent).as_posix()
                self._pending[name] = path
                if len(self._pending) >= KAGGLE_BATCH_FILES:
                    self.flush()
        elif self.repo:
            try:
                with self._release_lock:
                    if tag not in self._created_tags:
                        ensure_named_release(self.repo, tag, "Incremental sync page checkpoints")
                        self._created_tags.add(tag)
                upload_checkpoint_files(self.repo, tag, [path])
            except Exception:
                path.unlink(missing_ok=True)
                raise

    def flush(self) -> None:
        with self._release_lock:
            if self.store and self._pending:
                self.store.put(self._pending)
                self._pending.clear()

    def freeze_end(self, proposed_end: int) -> int:
        if self.store:
            self.store.restore(self.directory.parent, pattern=f"{self.tag}/*")
        elif self.repo:
            ensure_named_release(self.repo, self.tag, "Incremental sync window and generations")
            self._created_tags.add(self.tag)
            download_release_asset_matches(self.repo, self.tag, self.directory, "window.json")
            self._prefetch(self.tag, self.directory, "refetch-*.json")
        path = self.directory / "window.json"
        if not path.exists():
            data = json.dumps({"end_exclusive_ms": proposed_end}).encode("utf-8")
            self._store(path, data, self.tag)
        self.flush()
        return int(json.loads(path.read_bytes())["end_exclusive_ms"])

    def _chunk_key(self, chunk: ChunkSpec) -> str:
        return hashlib.sha256(chunk.chunk_id.encode("utf-8")).hexdigest()[:24]

    def _generation(self, chunk: ChunkSpec) -> int:
        key = self._chunk_key(chunk)
        pattern = f"refetch-{key}-*.json"
        latest = max(self.directory.glob(pattern), default=None)
        if latest is None:
            return 0
        record = json.loads(latest.read_bytes())
        if record["chunk_id"] != chunk.chunk_id:
            raise ValueError(f"Sync checkpoint generation scope conflicts for {chunk.chunk_id}")
        return int(record["generation"])

    def invalidate(self, chunk: ChunkSpec) -> None:
        """Supersede a rejected fetch on all runners without touching its neighbors."""
        generation = self._generation(chunk) + 1
        path = self.directory / f"refetch-{self._chunk_key(chunk)}-{generation:08d}.json"
        data = {"chunk_id": chunk.chunk_id, "generation": generation}
        self._store(path, json.dumps(data).encode("utf-8"), self.tag)
        self.flush()
        self._positions.pop(chunk.chunk_id, None)

    def _page_segment(self, chunk: ChunkSpec, generation: int, page: int) -> tuple[str, int]:
        group = self._groups.get(chunk.chunk_id)
        if group is None:
            suffix = self._chunk_key(chunk)
            length = PAGES_PER_RELEASE
        else:
            suffix = f"group{group}"
            length = PAGES_PER_GROUPED_SERIES
        return f"{self.tag}-{suffix}-g{generation}-p{page // length}", length

    def load(self, chunk: ChunkSpec) -> tuple[list[list], int | None, list[int], bool]:
        rows: list[list] = []
        overflows: list[int] = []
        cursor = None
        complete = False
        generation = self._generation(chunk)
        page = 0
        prefix = f"page-{self._chunk_key(chunk)}-"
        while not complete:
            tag, segment_length = self._page_segment(chunk, generation, page)
            segment_dir = self.directory / tag
            self._prefetch(tag, segment_dir, "page-*.json.gz")
            pages = sorted(segment_dir.glob(f"{prefix}*.json.gz"))
            for path in pages:
                data = json.loads(gzip.decompress(path.read_bytes()))
                if (
                    data["chunk"] != chunk.to_dict() or data["page"] != page
                    or data["generation"] != generation or complete
                ):
                    raise ValueError(f"Invalid sync checkpoint sequence for {chunk.chunk_id}")
                cursor, complete = data["cursor_ms"], data["complete"]
                overflows = data["overflows"]
                rows.extend(data["rows"])
                page += 1
            if len(pages) < segment_length:
                break
        self._positions[chunk.chunk_id] = PagePosition(generation, page, len(rows))
        if page == 0 and generation == 0:
            return self._load_legacy(chunk)
        return rows, cursor, overflows, complete

    def _load_legacy(self, chunk: ChunkSpec) -> tuple[list[list], int | None, list[int], bool]:
        pattern = f"delta-{chunk.chunk_id}-*.json.gz"
        self._prefetch(self.tag, self.directory, "delta-*.json.gz")
        latest = max(self.directory.glob(pattern), default=None)
        if latest is None:
            return [], None, [], False
        receipt = json.loads(gzip.decompress(latest.read_bytes()))
        if receipt["chunk"] != chunk.to_dict():
            raise ValueError(f"Legacy sync checkpoint does not match {chunk.chunk_id}")
        return receipt["rows"], receipt["cursor_ms"], receipt["overflows"], receipt["complete"]

    def save(
        self, chunk: ChunkSpec, rows: list[list], cursor: int | None,
        overflows: list[int], complete: bool = False,
    ) -> None:
        if not complete and cursor is None:
            raise ValueError("A partial sync checkpoint needs a resume cursor")
        if chunk.chunk_id not in self._positions:
            self.load(chunk)
        position = self._positions[chunk.chunk_id]
        if len(rows) < position.row_count:
            raise ValueError(f"Sync checkpoint shrank for {chunk.chunk_id}")
        page, generation = position.next_page, position.generation
        tag, _ = self._page_segment(chunk, generation, page)
        payload = json.dumps({
            "chunk": chunk.to_dict(), "cursor_ms": cursor, "overflows": sorted(set(overflows)),
            "rows": rows[position.row_count:], "complete": complete, "page": page,
            "generation": generation,
        }, separators=(",", ":")).encode("utf-8")
        path = self.directory / tag / f"page-{self._chunk_key(chunk)}-{page:08d}.json.gz"
        self._store(path, gzip.compress(payload, compresslevel=1, mtime=0), tag)
        self._positions[chunk.chunk_id] = PagePosition(generation, page + 1, len(rows))
