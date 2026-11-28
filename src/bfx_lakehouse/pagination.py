"""Safe Bitfinex v2 paginators guarding against HTTP 500, partial-page stops, and ms ties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class JsonFetcher(Protocol):
    """Protocol implemented by BitfinexClient and test stubs."""

    def get_json(self, bucket: str, path: str, params: dict | None = None) -> list | dict: ...


@dataclass(frozen=True, slots=True)
class LiquidationPageResult:
    """Result of forward liquidation pagination including same-millisecond overflow count."""

    rows: list[list]
    cursor_ms: int
    ms_overflow_warnings: int


def fetch_forward_candles_or_stats(
    client: JsonFetcher,
    bucket: str,
    path: str,
    start_ms: int,
    end_ms: int,
    limit: int = 10000,
) -> list[list]:
    """Fetch [start_ms, end_ms) ascending rows from Bitfinex candles or stats1 endpoints."""
    if start_ms >= end_ms:
        return []

    collected: list[list] = []
    cursor = start_ms
    while cursor < end_ms:
        rows = client.get_json(
            bucket,
            path,
            {"sort": 1, "start": cursor, "end": end_ms, "limit": limit},
        )
        if not rows:
            break
        batch = [row for row in rows if cursor <= int(row[0]) < end_ms]
        collected.extend(batch)
        max_ts = max(int(row[0]) for row in rows)
        cursor = max(cursor + 1, max_ts + 1)
    return collected


def fetch_funding_stats_reverse(
    client: JsonFetcher,
    path: str,
    start_ms: int,
    end_ms: int,
    limit: int = 250,
) -> list[list]:
    """Fetch [start_ms, end_ms) funding/stats rows backwards via `end` (no `sort` support)."""
    if start_ms >= end_ms:
        return []
    cursor_end = end_ms - 1

    collected: list[list] = []
    while cursor_end >= start_ms:
        rows = client.get_json(
            "funding_stats",
            path,
            {"end": cursor_end, "limit": limit},
        )
        if not rows:
            break
        for row in rows:
            ts = int(row[0])
            if start_ms <= ts < end_ms:
                collected.append(row)
        min_ts = min(int(row[0]) for row in rows)
        next_end = min(cursor_end - 1, min_ts - 1)
        if next_end < start_ms:
            break
        cursor_end = next_end
    return collected


def _unwrap_liquidation_row(raw: list) -> list:
    if raw and isinstance(raw[0], list):
        return raw[0]
    return raw


def fetch_liquidations_forward(
    client: JsonFetcher,
    start_ms: int,
    end_ms: int,
    limit: int = 500,
) -> LiquidationPageResult:
    """Fetch [start_ms, end_ms) liquidations preserving same-millisecond boundary events."""
    if start_ms >= end_ms:
        return LiquidationPageResult(rows=[], cursor_ms=start_ms, ms_overflow_warnings=0)

    collected: list[list] = []
    cursor = start_ms
    overflow_warnings = 0

    while cursor < end_ms:
        raw_rows = client.get_json(
            "liquidations",
            "/v2/liquidations/hist",
            {"sort": 1, "start": cursor, "end": end_ms, "limit": limit},
        )
        if not raw_rows:
            break

        unwrapped = [_unwrap_liquidation_row(r) for r in raw_rows]
        timestamps = [int(r[2]) for r in unwrapped]
        min_ts = min(timestamps)
        max_ts = max(timestamps)

        for row in unwrapped:
            ts = int(row[2])
            if cursor <= ts < end_ms:
                collected.append(row)

        if len(unwrapped) >= limit:
            if max_ts > cursor and max_ts > min_ts:
                next_cursor = max_ts
            else:
                # Single-ms overflow or non-advancing cursor: advance +1ms and warn.
                overflow_warnings += 1
                next_cursor = max(cursor + 1, max_ts + 1)
        else:
            next_cursor = max(cursor + 1, max_ts + 1)

        cursor = next_cursor

    return LiquidationPageResult(
        rows=collected,
        cursor_ms=cursor,
        ms_overflow_warnings=overflow_warnings,
    )
