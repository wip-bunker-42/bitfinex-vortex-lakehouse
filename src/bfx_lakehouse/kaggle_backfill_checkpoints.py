"""Batch persistence and manifest-scoped restore for Kaggle-backed backfill workers."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from bfx_lakehouse.checkpoint import (
    sha256_file,
    validate_complete_receipt,
)
from bfx_lakehouse.chunks import ChunkSpec
from bfx_lakehouse.kaggle_checkpoint_store import KaggleCheckpointStore

GITHUB_CHECKPOINT_SLOTS = 19


def worker_checkpoint_store(ref: str, slot: int) -> KaggleCheckpointStore:
    if not 1 <= slot <= GITHUB_CHECKPOINT_SLOTS:
        raise ValueError("GitHub checkpoint slot must be between 1 and 19")
    return KaggleCheckpointStore(f"{ref}-gh-{slot:02d}")


def save_worker_batch(
    store: KaggleCheckpointStore, directory: Path, chunks: list[ChunkSpec],
) -> None:
    files = {}
    for chunk in chunks:
        for suffix in (".parquet", ".meta.json", ".part.parquet", ".part.meta.json"):
            path = directory / f"{chunk.chunk_id}{suffix}"
            if path.is_file():
                files[path.name] = path
    store.put(files)


class KaggleBackfillCheckpoints:
    """Read the indexes of independent, single-writer dataset shards."""

    def __init__(self, ref: str, github_slots: int = GITHUB_CHECKPOINT_SLOTS) -> None:
        if not 0 <= github_slots <= GITHUB_CHECKPOINT_SLOTS:
            raise ValueError("Too many GitHub checkpoint slots")
        self.control = KaggleCheckpointStore(f"{ref}-leases")
        self.local = KaggleCheckpointStore(f"{ref}-local")
        self.kaggle = KaggleCheckpointStore(f"{ref}-notebooks")
        self.github = {
            slot: worker_checkpoint_store(ref, slot) for slot in range(1, github_slots + 1)
        }
        self.stores = [self.local, self.kaggle, *self.github.values()]
        self._polled = False
        self._offset = 0

    def poll(self, *, all_stores: bool = False) -> set[str]:
        if all_stores or not self._polled:
            targets = self.stores
        else:
            count = min(6, len(self.stores))
            targets = (self.stores * 2)[self._offset:self._offset + count]
            self._offset = (self._offset + count) % len(self.stores)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(KaggleCheckpointStore.refresh, targets))
        self._polled = True
        return {name for store in self.stores for name in store.files}

    def _sources(self, chunks: list[ChunkSpec]) -> dict[str, tuple[KaggleCheckpointStore, dict]]:
        sources = {}
        for chunk in chunks:
            cid = chunk.chunk_id
            receipt = f"{cid}.meta.json"
            payload = f"{cid}.parquet"
            for store in self.stores:
                if receipt not in store.receipts or payload not in store.files:
                    continue
                meta = validate_complete_receipt(json.loads(store.receipts[receipt]), chunk)
                if store.files[payload][1] != meta["sha256"]:
                    raise ValueError(f"Kaggle checkpoint payload disagrees with {receipt}")
                if cid in sources and sources[cid][1]["sha256"] != meta["sha256"]:
                    raise ValueError(f"Conflicting completed Kaggle checkpoint: {cid}")
                sources.setdefault(cid, (store, meta))
        return sources

    def verified_completed(self, chunks: list[ChunkSpec]) -> set[str]:
        return set(self._sources(chunks))

    def reconcile_finished_slots(self, slots: set[int]) -> set[str]:
        targets = [self.github[slot] for slot in sorted(slots)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(KaggleCheckpointStore.refresh, targets))
        return {name for store in targets for name in store.files}

    def restore(self, directory: Path, chunks: list[ChunkSpec]) -> None:
        self.poll(all_stores=True)
        sources = self._sources(chunks)
        missing = sorted({c.chunk_id for c in chunks} - sources.keys())
        if missing:
            raise RuntimeError(f"Missing completed Kaggle checkpoints: {missing[:5]}")
        for store in self.stores:
            names = {
                f"{cid}{suffix}"
                for cid, (source, _) in sources.items() if source is store
                for suffix in (".parquet", ".meta.json")
            }
            if names:
                store.restore(directory, names=names)
        for cid, (_, meta) in sources.items():
            path = directory / f"{cid}.parquet"
            if sha256_file(path) != meta["sha256"]:
                raise ValueError(f"Kaggle checkpoint failed SHA-256 verification: {cid}")
            if pq.ParquetFile(path).metadata.num_rows != meta["row_count"]:
                raise ValueError(f"Kaggle checkpoint row count mismatch: {cid}")
