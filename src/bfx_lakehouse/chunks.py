"""Deterministic chunk planning, dynamic worker queue selection, and Kaggle batching."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

from bfx_lakehouse.catalog import RATE_LIMITS
from bfx_lakehouse.discovery import DAY_MS, SeriesDiscovery

DEFAULT_SLICE_DAYS: dict[str, int] = {
    "liquidations": 30,
    "stats1": 180,
    "funding_stats": 365,
    "candles": 365,
}

BUCKET_PRIORITY: dict[str, int] = {
    "liquidations": 0,
    "stats1": 1,
    "funding_stats": 2,
    "candles": 3,
}


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """Bounded half-open [start_ms, end_ms) fetch unit."""

    chunk_id: str
    series_id: str
    endpoint_family: str
    bucket: str
    symbol: str
    extra: str
    start_ms: int
    end_ms: int
    priority: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ChunkSpec:
        return cls(**data)


def make_chunk_id(series_id: str, start_ms: int, end_ms: int) -> str:
    """Create a filesystem- and release-asset-safe deterministic chunk identifier."""
    safe_series = series_id.replace(":", "__").replace("/", "_")
    digest = hashlib.sha1(f"{series_id}:{start_ms}:{end_ms}".encode()).hexdigest()[:8]
    return f"{safe_series}__{start_ms}_{end_ms}_{digest}"


def build_chunk_manifest(
    discoveries: dict[str, SeriesDiscovery],
    end_ms: int,
    slice_days_by_family: dict[str, int] | None = None,
) -> list[ChunkSpec]:
    """Slice all discovered active series into deterministic, prioritized chunks."""
    slice_map = slice_days_by_family or DEFAULT_SLICE_DAYS
    chunks: list[ChunkSpec] = []

    for series_id in sorted(discoveries):
        disc = discoveries[series_id]
        if disc.earliest_ms is None or disc.earliest_ms >= end_ms:
            continue

        slice_ms = slice_map[disc.endpoint_family] * DAY_MS
        prio = BUCKET_PRIORITY[disc.bucket]
        cursor = disc.earliest_ms
        while cursor < end_ms:
            chunk_end = min(end_ms, cursor + slice_ms)
            chunks.append(
                ChunkSpec(
                    chunk_id=make_chunk_id(series_id, cursor, chunk_end),
                    series_id=series_id,
                    endpoint_family=disc.endpoint_family,
                    bucket=disc.bucket,
                    symbol=disc.symbol,
                    extra=disc.extra,
                    start_ms=cursor,
                    end_ms=chunk_end,
                    priority=prio,
                )
            )
            cursor = chunk_end

    chunks.sort(key=lambda c: (c.priority, c.start_ms, c.series_id))
    return chunks


def select_next_chunk(
    chunks: list[ChunkSpec],
    completed_ids: set[str],
    leased_ids: set[str],
    blocked_buckets: set[str],
) -> ChunkSpec | None:
    """Pick the highest-priority pending chunk whose bucket is not blocked on this worker."""
    for chunk in chunks:
        if chunk.chunk_id in completed_ids or chunk.chunk_id in leased_ids:
            continue
        if chunk.bucket in blocked_buckets:
            continue
        return chunk
    return None


def estimate_chunk_minutes(chunk: ChunkSpec) -> float:
    """Conservatively estimate worker wall-clock minutes for a chunk."""
    days = max(0.01, (chunk.end_ms - chunk.start_ms) / DAY_MS)
    rpm = RATE_LIMITS[chunk.bucket].requests_per_min
    if chunk.bucket == "liquidations":
        est_pages = max(2.0, days / 2.0)
    elif chunk.bucket == "funding_stats":
        est_pages = max(1.0, (days * 24.0) / 250.0)
    else:
        est_pages = max(1.0, (days * 1440.0) / 10000.0)
    return max(0.25, (est_pages / rpm) * 1.15)


def build_kaggle_batch(
    chunks: list[ChunkSpec],
    completed_ids: set[str],
    leased_ids: set[str],
    max_estimated_minutes: float = 18.0,
) -> list[ChunkSpec]:
    """Pack a short (~15-20 min) high-priority batch of chunks for one Kaggle worker run."""
    batch: list[ChunkSpec] = []
    used_minutes = 0.0
    for chunk in chunks:
        if chunk.chunk_id in completed_ids or chunk.chunk_id in leased_ids:
            continue
        est = estimate_chunk_minutes(chunk)
        if batch and (used_minutes + est) > max_estimated_minutes:
            continue
        batch.append(chunk)
        used_minutes += est
        if used_minutes >= max_estimated_minutes:
            break
    return batch
