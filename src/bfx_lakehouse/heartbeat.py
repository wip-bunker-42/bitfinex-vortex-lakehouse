"""Multi-signal exchange heartbeat builder and verified chunk coverage intervals."""

from __future__ import annotations

from bisect import bisect_right

import pyarrow as pa

MINUTE_MS = 60_000


def build_exchange_heartbeat(
    start_ms: int,
    end_ms_inclusive: int,
    observed_candle_ts_by_sym: dict[str, set[int]],
    observed_stats1_ts_by_key: dict[str, set[int]],
) -> pa.Table:
    """Build a 1m UTC Arrow table distinguishing exchange-live minutes from outages."""
    if end_ms_inclusive < start_ms:
        return pa.table(
            {
                "ts_utc": pa.array([], type=pa.timestamp("ms", tz="UTC")),
                "exchange_alive": pa.array([], type=pa.bool_()),
                "candle_signals": pa.array([], type=pa.int8()),
                "stats_signals": pa.array([], type=pa.int8()),
            }
        )

    aligned_start = (start_ms // MINUTE_MS) * MINUTE_MS
    aligned_end = (end_ms_inclusive // MINUTE_MS) * MINUTE_MS
    total_minutes = ((aligned_end - aligned_start) // MINUTE_MS) + 1

    candle_counts = bytearray(total_minutes)
    stats_counts = bytearray(total_minutes)

    for ts_set in observed_candle_ts_by_sym.values():
        for ts in ts_set:
            aligned_ts = (ts // MINUTE_MS) * MINUTE_MS
            if aligned_start <= aligned_ts <= aligned_end:
                idx = (aligned_ts - aligned_start) // MINUTE_MS
                if candle_counts[idx] < 127:
                    candle_counts[idx] += 1

    for ts_set in observed_stats1_ts_by_key.values():
        for ts in ts_set:
            aligned_ts = (ts // MINUTE_MS) * MINUTE_MS
            if aligned_start <= aligned_ts <= aligned_end:
                idx = (aligned_ts - aligned_start) // MINUTE_MS
                if stats_counts[idx] < 127:
                    stats_counts[idx] += 1

    ts_values = range(aligned_start, aligned_end + 1, MINUTE_MS)
    alive_values = [(candle_counts[i] > 0 or stats_counts[i] > 0) for i in range(total_minutes)]

    return pa.table(
        {
            "ts_utc": pa.array(ts_values, type=pa.timestamp("ms", tz="UTC")),
            "exchange_alive": pa.array(alive_values, type=pa.bool_()),
            "candle_signals": pa.array(list(candle_counts), type=pa.int8()),
            "stats_signals": pa.array(list(stats_counts), type=pa.int8()),
        }
    )


def covered_minutes_from_chunks(
    chunk_metas: list[dict], series_id: str, *, merge: bool = True
) -> list[tuple[int, int]]:
    """Return sorted, merged half-open [start_ms, end_ms) intervals with status == COMPLETE."""
    raw_intervals = sorted(
        (int(m["start_ms"]), int(m["end_ms"]))
        for m in chunk_metas
        if m.get("series_id") == series_id
        and m.get("status") == "COMPLETE"
        and int(m["end_ms"]) > int(m["start_ms"])
    )
    if not raw_intervals or not merge:
        return raw_intervals

    merged: list[tuple[int, int]] = [raw_intervals[0]]
    for s, e in raw_intervals[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def is_minute_covered(ts_ms: int, intervals: list[tuple[int, int]]) -> bool:
    """Return True iff ts_ms falls inside any merged [start_ms, end_ms) interval."""
    if not intervals:
        return False
    starts = [iv[0] for iv in intervals]
    idx = bisect_right(starts, ts_ms) - 1
    if idx < 0:
        return False
    s, e = intervals[idx]
    return s <= ts_ms < e
