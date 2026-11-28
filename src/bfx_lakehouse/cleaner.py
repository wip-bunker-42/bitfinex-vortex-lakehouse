"""Domain cleaners, schema normalizers, and outage-preserving status encoders."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass

import pyarrow as pa

from bfx_lakehouse.catalog import TARGET_PAIR_SYMBOLS, is_futures_symbol
from bfx_lakehouse.heartbeat import MINUTE_MS, is_minute_covered
from bfx_lakehouse.liquidation_pages import liquidation_event

HOUR_MS = 3_600_000
FIVE_MIN_MS = 300_000

STATUS_OBSERVED = 0
STATUS_NO_TRADE_FFILL = 1
STATUS_MISSING_SOURCE = 2


@dataclass(frozen=True, slots=True)
class CleanResult:
    """Normalized Arrow table paired with upstream anomaly counts."""

    table: pa.Table
    anomalies: dict[str, int]


def _align_minute(ts_ms: int) -> int:
    return (ts_ms // MINUTE_MS) * MINUTE_MS


def _is_finite(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, int | float) and math.isfinite(float(val))


def clean_candles_1m(
    raw_rows: list[list],
    start_ms: int | None,
    end_ms_inclusive: int,
    alive_set: set[int],
    coverage_intervals: list[tuple[int, int]],
    seed_prev_close: float | None = None,
) -> CleanResult:
    """Clean Bitfinex [MTS, OPEN, CLOSE, HIGH, LOW, VOLUME] into canonical 1m OHLCV grid."""
    anomalies = {"ohlc_clamped": 0, "negative_volume": 0, "non_finite_skipped": 0}
    obs_map: dict[int, tuple[float, float, float, float, float]] = {}
    bad_ts: set[int] = set()

    for row in raw_rows:
        if not isinstance(row, list) or not row or not _is_finite(row[0]):
            anomalies["non_finite_skipped"] += 1
            continue
        ts = _align_minute(int(row[0]))
        if len(row) < 6 or not all(_is_finite(x) for x in row[1:6]):
            anomalies["non_finite_skipped"] += 1
            bad_ts.add(ts)
            obs_map.pop(ts, None)
            continue
        o, c, h, lo, v = map(float, row[1:6])
        adj_h = max(h, o, c)
        adj_l = min(lo, o, c)
        if adj_h != h or adj_l != lo:
            anomalies["ohlc_clamped"] += 1
            h, lo = adj_h, adj_l
        if v < 0:
            anomalies["negative_volume"] += 1
            v = 0.0
        bad_ts.discard(ts)
        obs_map[ts] = (o, h, lo, c, v)

    schema = pa.schema(
        [
            ("ts_utc", pa.timestamp("ms", tz="UTC")),
            ("open", pa.float64()),
            ("high", pa.float64()),
            ("low", pa.float64()),
            ("close", pa.float64()),
            ("volume", pa.float64()),
            ("bar_status", pa.int8()),
            ("is_filled", pa.bool_()),
        ]
    )
    if not obs_map and start_ms is None:
        return CleanResult(pa.Table.from_pylist([], schema=schema), anomalies)

    grid_start = _align_minute(start_ms if start_ms is not None else min(obs_map))
    grid_end = _align_minute(end_ms_inclusive)
    if grid_end < grid_start:
        return CleanResult(pa.Table.from_pylist([], schema=schema), anomalies)

    # A successful empty fetch and other feeds' activity alone do not confirm zero trades.
    observed_times = sorted(obs_map)
    confirmed_coverage: list[tuple[int, int]] = []
    for start, end in sorted(coverage_intervals):
        i = bisect_left(observed_times, start)
        if i == len(observed_times) or observed_times[i] >= end:
            continue
        if confirmed_coverage and start <= confirmed_coverage[-1][1]:
            prior_start, prior_end = confirmed_coverage[-1]
            confirmed_coverage[-1] = (prior_start, max(prior_end, end))
        else:
            confirmed_coverage.append((start, end))

    ts_col: list[int] = []
    open_col: list[float | None] = []
    high_col: list[float | None] = []
    low_col: list[float | None] = []
    close_col: list[float | None] = []
    vol_col: list[float | None] = []
    status_col: list[int] = []
    filled_col: list[bool] = []

    prev_close: float | None = seed_prev_close
    for ts in range(grid_start, grid_end + 1, MINUTE_MS):
        ts_col.append(ts)
        obs = None if ts in bad_ts else obs_map.get(ts)
        if obs is not None:
            o, h, lo, c, v = obs
            open_col.append(o)
            high_col.append(h)
            low_col.append(lo)
            close_col.append(c)
            vol_col.append(v)
            status_col.append(STATUS_OBSERVED)
            filled_col.append(False)
            prev_close = c
        elif (
            ts not in bad_ts
            and prev_close is not None
            and ts in alive_set
            and is_minute_covered(ts, confirmed_coverage)
        ):
            open_col.append(prev_close)
            high_col.append(prev_close)
            low_col.append(prev_close)
            close_col.append(prev_close)
            vol_col.append(0.0)
            status_col.append(STATUS_NO_TRADE_FFILL)
            filled_col.append(True)
        else:
            open_col.append(None)
            high_col.append(None)
            low_col.append(None)
            close_col.append(None)
            vol_col.append(None)
            status_col.append(STATUS_MISSING_SOURCE)
            filled_col.append(False)
            # Never forward-fill pre-gap closes across missing-source / malformed gaps.
            prev_close = None

    table = pa.table(
        {
            "ts_utc": pa.array(ts_col, type=pa.timestamp("ms", tz="UTC")),
            "open": pa.array(open_col, type=pa.float64()),
            "high": pa.array(high_col, type=pa.float64()),
            "low": pa.array(low_col, type=pa.float64()),
            "close": pa.array(close_col, type=pa.float64()),
            "volume": pa.array(vol_col, type=pa.float64()),
            "bar_status": pa.array(status_col, type=pa.int8()),
            "is_filled": pa.array(filled_col, type=pa.bool_()),
        },
        schema=schema,
    )
    return CleanResult(table, anomalies)


def _dedup_stats1_rows(raw_rows: list[list], anomalies: dict[str, int]) -> dict[int, float]:
    obs: dict[int, float] = {}
    for row in raw_rows:
        if len(row) < 2 or not _is_finite(row[1]):
            anomalies["non_finite_skipped"] += 1
            continue
        obs[_align_minute(int(row[0]))] = float(row[1])
    return obs


def clean_pair_credits_1m(
    raw_rows: list[list],
    start_ms: int | None,
    end_ms_inclusive: int,
    coverage_intervals: list[tuple[int, int]],
) -> CleanResult:
    """Clean single-stream stats1 credits.size.sym without zero-fill on skipped ticks."""
    anomalies = {"non_finite_skipped": 0}
    obs = _dedup_stats1_rows(raw_rows, anomalies)
    schema = pa.schema(
        [
            ("ts_utc", pa.timestamp("ms", tz="UTC")),
            ("credits_size", pa.float64()),
            ("bar_status", pa.int8()),
        ]
    )
    if not obs and start_ms is None:
        return CleanResult(pa.Table.from_pylist([], schema=schema), anomalies)

    grid_start = _align_minute(start_ms if start_ms is not None else min(obs))
    grid_end = _align_minute(end_ms_inclusive)
    if grid_end < grid_start:
        return CleanResult(pa.Table.from_pylist([], schema=schema), anomalies)

    ts_col: list[int] = []
    val_col: list[float | None] = []
    status_col: list[int] = []
    for ts in range(grid_start, grid_end + 1, MINUTE_MS):
        ts_col.append(ts)
        val = obs.get(ts)
        if val is not None:
            val_col.append(val)
            status_col.append(STATUS_OBSERVED)
        else:
            val_col.append(None)
            status_col.append(STATUS_MISSING_SOURCE)

    table = pa.table(
        {
            "ts_utc": pa.array(ts_col, type=pa.timestamp("ms", tz="UTC")),
            "credits_size": pa.array(val_col, type=pa.float64()),
            "bar_status": pa.array(status_col, type=pa.int8()),
        },
        schema=schema,
    )
    return CleanResult(table, anomalies)


def _build_dual_stats1_columns(
    left_rows: list[list],
    right_rows: list[list],
    end_ms_inclusive: int,
    left_coverage: list[tuple[int, int]],
    right_coverage: list[tuple[int, int]],
    start_ms: int | None = None,
) -> tuple[
    list[int],
    list[float | None],
    list[float | None],
    list[int],
    list[int],
    dict[str, int],
]:
    anomalies = {"non_finite_skipped": 0}
    left_obs = _dedup_stats1_rows(left_rows, anomalies)
    right_obs = _dedup_stats1_rows(right_rows, anomalies)
    if not left_obs and not right_obs and start_ms is None:
        return [], [], [], [], [], anomalies

    candidates = []
    if start_ms is not None:
        candidates.append(_align_minute(start_ms))
    else:
        if left_obs:
            candidates.append(min(left_obs))
        if right_obs:
            candidates.append(min(right_obs))
    grid_start = min(candidates)
    grid_end = _align_minute(end_ms_inclusive)
    if grid_end < grid_start:
        return [], [], [], [], [], anomalies

    ts_col: list[int] = []
    l_vals: list[float | None] = []
    r_vals: list[float | None] = []
    l_stats: list[int] = []
    r_stats: list[int] = []

    for ts in range(grid_start, grid_end + 1, MINUTE_MS):
        ts_col.append(ts)
        lv = left_obs.get(ts)
        rv = right_obs.get(ts)
        if lv is not None:
            l_vals.append(lv)
            l_stats.append(STATUS_OBSERVED)
        else:
            l_vals.append(None)
            l_stats.append(STATUS_MISSING_SOURCE)

        if rv is not None:
            r_vals.append(rv)
            r_stats.append(STATUS_OBSERVED)
        else:
            r_vals.append(None)
            r_stats.append(STATUS_MISSING_SOURCE)

    return ts_col, l_vals, r_vals, l_stats, r_stats, anomalies


def clean_positions_1m(
    long_rows: list[list],
    short_rows: list[list],
    end_ms_inclusive: int,
    long_coverage: list[tuple[int, int]],
    short_coverage: list[tuple[int, int]],
    start_ms: int | None = None,
) -> CleanResult:
    """Join margin long/short pos.size preserving independent per-side status columns."""
    ts_col, l_vals, r_vals, l_stats, r_stats, anomalies = _build_dual_stats1_columns(
        long_rows, short_rows, end_ms_inclusive, long_coverage, short_coverage, start_ms=start_ms
    )
    ratios = [
        (lv / rv) if (lv is not None and rv is not None and rv != 0.0) else None
        for lv, rv in zip(l_vals, r_vals, strict=True)
    ]
    schema = pa.schema(
        [
            ("ts_utc", pa.timestamp("ms", tz="UTC")),
            ("pos_long", pa.float64()),
            ("pos_short", pa.float64()),
            ("long_short_ratio", pa.float64()),
            ("long_status", pa.int8()),
            ("short_status", pa.int8()),
        ]
    )
    table = pa.table(
        {
            "ts_utc": pa.array(ts_col, type=pa.timestamp("ms", tz="UTC")),
            "pos_long": pa.array(l_vals, type=pa.float64()),
            "pos_short": pa.array(r_vals, type=pa.float64()),
            "long_short_ratio": pa.array(ratios, type=pa.float64()),
            "long_status": pa.array(l_stats, type=pa.int8()),
            "short_status": pa.array(r_stats, type=pa.int8()),
        },
        schema=schema,
    )
    return CleanResult(table, anomalies)


def clean_funding_metrics_1m(
    funding_rows: list[list],
    credits_rows: list[list],
    end_ms_inclusive: int,
    funding_coverage: list[tuple[int, int]],
    credits_coverage: list[tuple[int, int]],
    start_ms: int | None = None,
) -> CleanResult:
    """Join funding.size & credits.size preserving independent per-stream status columns."""
    ts_col, f_vals, c_vals, f_stats, c_stats, anomalies = _build_dual_stats1_columns(
        funding_rows,
        credits_rows,
        end_ms_inclusive,
        funding_coverage,
        credits_coverage,
        start_ms=start_ms,
    )
    ratios = [
        (cv / fv) if (fv is not None and cv is not None and fv > 0.0) else None
        for fv, cv in zip(f_vals, c_vals, strict=True)
    ]
    schema = pa.schema(
        [
            ("ts_utc", pa.timestamp("ms", tz="UTC")),
            ("funding_size", pa.float64()),
            ("credits_size", pa.float64()),
            ("utilization_ratio", pa.float64()),
            ("funding_status", pa.int8()),
            ("credits_status", pa.int8()),
        ]
    )
    table = pa.table(
        {
            "ts_utc": pa.array(ts_col, type=pa.timestamp("ms", tz="UTC")),
            "funding_size": pa.array(f_vals, type=pa.float64()),
            "credits_size": pa.array(c_vals, type=pa.float64()),
            "utilization_ratio": pa.array(ratios, type=pa.float64()),
            "funding_status": pa.array(f_stats, type=pa.int8()),
            "credits_status": pa.array(c_stats, type=pa.int8()),
        },
        schema=schema,
    )
    return CleanResult(table, anomalies)


def _float_or_none(val: object, anomalies: dict[str, int]) -> float | None:
    if val is None:
        return None
    if _is_finite(val):
        return float(val)
    anomalies["non_finite_skipped"] += 1
    return None


def clean_funding_stats_1h(
    raw_rows: list[list],
    end_ms_inclusive: int,
    coverage_intervals: list[tuple[int, int]],
    start_ms: int | None = None,
) -> CleanResult:
    """Clean hourly :05:00 UTC funding/stats snapshots onto dense hourly grid (no ffill)."""
    anomalies = {"funding_stats_off_slot": 0, "non_finite_skipped": 0}
    slot_obs: dict[
        int,
        tuple[int, float | None, float | None, float | None, float | None, float | None],
    ] = {}

    for row in raw_rows:
        if len(row) < 12:
            continue
        raw_ts = int(row[0])
        nearest_slot = round((raw_ts - FIVE_MIN_MS) / HOUR_MS) * HOUR_MS + FIVE_MIN_MS
        if abs(raw_ts - nearest_slot) > MINUTE_MS:
            anomalies["funding_stats_off_slot"] += 1
            continue
        frr_raw = _float_or_none(row[3], anomalies)
        avg_p = _float_or_none(row[4], anomalies)
        famt = _float_or_none(row[7], anomalies)
        fused = _float_or_none(row[8], anomalies)
        fbelow = _float_or_none(row[11], anomalies)
        if frr_raw is None and famt is None and fused is None:
            continue
        existing = slot_obs.get(nearest_slot)
        if existing is None or abs(raw_ts - nearest_slot) <= abs(existing[0] - nearest_slot):
            slot_obs[nearest_slot] = (raw_ts, frr_raw, avg_p, famt, fused, fbelow)

    schema = pa.schema(
        [
            ("ts_utc", pa.timestamp("ms", tz="UTC")),
            ("source_ts_utc", pa.timestamp("ms", tz="UTC")),
            ("frr_raw", pa.float64()),
            ("frr_daily", pa.float64()),
            ("frr_apr", pa.float64()),
            ("avg_period", pa.float64()),
            ("funding_amount", pa.float64()),
            ("funding_amount_used", pa.float64()),
            ("funding_below_threshold", pa.float64()),
            ("row_status", pa.int8()),
        ]
    )
    if not slot_obs and start_ms is None:
        return CleanResult(pa.Table.from_pylist([], schema=schema), anomalies)

    if start_ms is not None:
        # First :05:00 slot >= start_ms
        rem = (start_ms - FIVE_MIN_MS) % HOUR_MS
        grid_start = start_ms if rem == 0 else start_ms + (HOUR_MS - rem)
    else:
        grid_start = min(slot_obs)
    grid_end = ((end_ms_inclusive - FIVE_MIN_MS) // HOUR_MS) * HOUR_MS + FIVE_MIN_MS
    if grid_end < grid_start:
        return CleanResult(pa.Table.from_pylist([], schema=schema), anomalies)

    ts_col: list[int] = []
    src_col: list[int | None] = []
    frr_raw_col: list[float | None] = []
    frr_daily_col: list[float | None] = []
    frr_apr_col: list[float | None] = []
    avg_period_col: list[float | None] = []
    f_amt_col: list[float | None] = []
    f_used_col: list[float | None] = []
    f_below_col: list[float | None] = []
    status_col: list[int] = []

    for slot in range(grid_start, grid_end + 1, HOUR_MS):
        ts_col.append(slot)
        obs = slot_obs.get(slot)
        if obs is not None:
            raw_ts, frr_raw, avg_p, famt, fused, fbelow = obs
            src_col.append(raw_ts)
            frr_raw_col.append(frr_raw)
            frr_daily_col.append(frr_raw * 365.0 if frr_raw is not None else None)
            frr_apr_col.append(frr_raw * 365.0 * 365.0 if frr_raw is not None else None)
            avg_period_col.append(avg_p)
            f_amt_col.append(famt)
            f_used_col.append(fused)
            f_below_col.append(fbelow)
            status_col.append(STATUS_OBSERVED)
        else:
            src_col.append(None)
            frr_raw_col.append(None)
            frr_daily_col.append(None)
            frr_apr_col.append(None)
            avg_period_col.append(None)
            f_amt_col.append(None)
            f_used_col.append(None)
            f_below_col.append(None)
            status_col.append(STATUS_MISSING_SOURCE)

    table = pa.table(
        {
            "ts_utc": pa.array(ts_col, type=pa.timestamp("ms", tz="UTC")),
            "source_ts_utc": pa.array(src_col, type=pa.timestamp("ms", tz="UTC")),
            "frr_raw": pa.array(frr_raw_col, type=pa.float64()),
            "frr_daily": pa.array(frr_daily_col, type=pa.float64()),
            "frr_apr": pa.array(frr_apr_col, type=pa.float64()),
            "avg_period": pa.array(avg_period_col, type=pa.float64()),
            "funding_amount": pa.array(f_amt_col, type=pa.float64()),
            "funding_amount_used": pa.array(f_used_col, type=pa.float64()),
            "funding_below_threshold": pa.array(f_below_col, type=pa.float64()),
            "row_status": pa.array(status_col, type=pa.int8()),
        },
        schema=schema,
    )
    return CleanResult(table, anomalies)


def clean_liquidations(
    raw_rows: list[list],
    futures_symbols: set[str] | frozenset[str] | None = None,
    target_symbols: set[str] | frozenset[str] = TARGET_PAIR_SYMBOLS,
) -> CleanResult:
    """Filter spot/margin liquidations only and deduplicate full lifecycle events safely."""
    anomalies = {"futures_filtered": 0, "duplicates_dropped": 0}
    seen: set[tuple] = set()
    records: list[tuple] = []

    for raw in raw_rows:
        _, dedup_key = liquidation_event(raw)
        symbol = dedup_key[2]
        if is_futures_symbol(symbol, futures_symbols):
            anomalies["futures_filtered"] += 1
            continue
        if dedup_key in seen:
            anomalies["duplicates_dropped"] += 1
            continue
        seen.add(dedup_key)
        records.append(dedup_key)

    records.sort(
        key=lambda k: (
            k[1],  # ts_ms
            k[0],  # pos_id
            k[2],  # symbol
            k[3],  # is_match
            k[4],  # is_market_sold
            k[5],  # amount_signed
            k[7] is None,
            k[7] if k[7] is not None else 0.0,
        )
    )

    schema = pa.schema(
        [
            ("pos_id", pa.int64()),
            ("ts_utc", pa.timestamp("ms", tz="UTC")),
            ("symbol", pa.string()),
            ("is_target_pair", pa.bool_()),
            ("side", pa.string()),
            ("amount_signed", pa.float64()),
            ("abs_amount", pa.float64()),
            ("base_price", pa.float64()),
            ("price_acquired", pa.float64()),
            ("is_match", pa.int8()),
            ("is_market_sold", pa.int8()),
        ]
    )

    table = pa.table(
        {
            "pos_id": pa.array([r[0] for r in records], type=pa.int64()),
            "ts_utc": pa.array([r[1] for r in records], type=pa.timestamp("ms", tz="UTC")),
            "symbol": pa.array([r[2] for r in records], type=pa.string()),
            "is_target_pair": pa.array([r[2] in target_symbols for r in records], type=pa.bool_()),
            "side": pa.array(
                ["long" if r[5] >= 0 else "short" for r in records], type=pa.string()
            ),
            "amount_signed": pa.array([r[5] for r in records], type=pa.float64()),
            "abs_amount": pa.array([abs(r[5]) for r in records], type=pa.float64()),
            "base_price": pa.array([r[6] for r in records], type=pa.float64()),
            "price_acquired": pa.array([r[7] for r in records], type=pa.float64()),
            "is_match": pa.array([r[3] for r in records], type=pa.int8()),
            "is_market_sold": pa.array([r[4] for r in records], type=pa.int8()),
        },
        schema=schema,
    )
    return CleanResult(table, anomalies)
