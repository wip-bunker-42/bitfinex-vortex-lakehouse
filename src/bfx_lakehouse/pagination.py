"""Safe Bitfinex v2 paginators guarding against HTTP 500, partial-page stops, and ms ties."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from bfx_lakehouse.liquidation_pages import LiquidationPages


class WorkerDeadlineReached(Exception):
    """Raised mid-pagination when soft worker deadline is reached so partial pages flush."""


class JsonFetcher(Protocol):
    """Protocol implemented by BitfinexClient and test stubs."""

    def get_json(self, bucket: str, path: str, params: dict | None = None) -> list | dict: ...


@dataclass(frozen=True, slots=True)
class LiquidationPageResult:
    """Result of forward liquidation pagination including same-millisecond overflow details."""

    rows: list[list]
    cursor_ms: int
    ms_overflow_warnings: int
    overflow_timestamps_ms: list[int] = field(default_factory=list)


def _require_list_response(rows: object, path: str) -> list:
    if not isinstance(rows, list):
        raise ValueError(f"Expected list response from {path}, got {type(rows).__name__}")
    return rows


def fetch_forward_candles_or_stats(
    client: JsonFetcher,
    bucket: str,
    path: str,
    start_ms: int,
    end_ms: int,
    limit: int = 10000,
    on_page: Callable[[list[list], int], None] | None = None,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> list[list]:
    """Fetch [start_ms, end_ms) ascending rows from Bitfinex candles or stats1 endpoints."""
    if start_ms >= end_ms:
        return []

    collected: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        if deadline_monotonic is not None and clock() >= deadline_monotonic:
            raise WorkerDeadlineReached(f"Soft deadline reached at cursor={cursor}")
        rows = _require_list_response(
            client.get_json(
                bucket,
                path,
                {"sort": 1, "start": cursor, "end": end_ms, "limit": limit},
            ),
            path,
        )
        if not rows:
            break
        batch = [row for row in rows if cursor <= int(row[0]) < end_ms]
        collected.extend(batch)
        max_ts = max(int(row[0]) for row in rows)
        cursor = max(cursor + 1, max_ts + 1)
        if on_page is not None:
            on_page(batch, cursor)
    return collected


def fetch_funding_stats_reverse(
    client: JsonFetcher,
    path: str,
    start_ms: int,
    end_ms: int,
    limit: int = 250,
    on_page: Callable[[list[list], int], None] | None = None,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> list[list]:
    """Fetch [start_ms, end_ms) funding/stats rows backwards via `end` (no `sort` support)."""
    if start_ms >= end_ms:
        return []
    cursor_end = end_ms - 1

    collected: list[list] = []
    while cursor_end >= start_ms:
        if deadline_monotonic is not None and clock() >= deadline_monotonic:
            raise WorkerDeadlineReached(f"Soft deadline reached at reverse_end={cursor_end}")
        rows = _require_list_response(
            client.get_json(
                "funding_stats",
                path,
                {"end": cursor_end, "limit": limit},
            ),
            path,
        )
        if not rows:
            break
        batch = []
        for row in rows:
            ts = int(row[0])
            if start_ms <= ts < end_ms:
                batch.append(row)
        collected.extend(batch)
        min_ts = min(int(row[0]) for row in rows)
        next_end = min(cursor_end - 1, min_ts - 1)
        if on_page is not None:
            on_page(batch, next_end)
        if next_end < start_ms:
            break
        cursor_end = next_end
    return collected


def fetch_liquidations_forward(
    client: JsonFetcher,
    start_ms: int,
    end_ms: int,
    limit: int = 500,
    on_page: Callable[[list[list], int, list[int]], None] | None = None,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    resume_rows: list[list] | None = None,
) -> LiquidationPageResult:
    """Fetch [start_ms, end_ms) liquidations preserving same-millisecond boundary events."""
    if start_ms >= end_ms:
        return LiquidationPageResult(rows=[], cursor_ms=start_ms, ms_overflow_warnings=0)

    collected: list[list] = []
    pages = LiquidationPages(start_ms, end_ms, limit, resume_rows)
    overflow_timestamps: list[int] = []

    while pages.cursor < end_ms:
        if deadline_monotonic is not None and clock() >= deadline_monotonic:
            raise WorkerDeadlineReached(f"Soft deadline reached at cursor={pages.cursor}")
        path = "/v2/liquidations/hist"
        raw_rows = _require_list_response(
            client.get_json(
                "liquidations",
                path,
                {"sort": 1, "start": pages.cursor, "end": end_ms, "limit": limit},
            ),
            path,
        )
        progress = pages.accept(raw_rows)
        if progress is not None:
            batch, cursor, overflow = progress
            collected.extend(batch)
            overflow_timestamps.extend(overflow)
            if on_page is not None and (raw_rows or batch):
                on_page(batch, cursor, overflow)

    return LiquidationPageResult(
        rows=collected,
        cursor_ms=pages.cursor,
        ms_overflow_warnings=len(overflow_timestamps),
        overflow_timestamps_ms=sorted(set(overflow_timestamps)),
    )
