"""Live Bitfinex series start-timestamp discovery and canonical API path resolution."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from bfx_lakehouse.catalog import (
    FUNDING_AGGREGATIONS,
    FUNDING_CURRENCIES,
    PAIR_CREDITS_COMBINATIONS,
    START_2021_MS,
    TRADING_PAIRS,
)
from bfx_lakehouse.pagination import JsonFetcher

DAY_MS = 86_400_000


@dataclass(frozen=True, slots=True)
class SeriesDiscovery:
    """Discovered start boundary and endpoint descriptor for a single logical series."""

    series_id: str
    endpoint_family: str  # "candles" | "stats1" | "funding_stats" | "liquidations"
    bucket: str  # "candles" | "stats1" | "funding_stats" | "liquidations"
    symbol: str
    extra: str
    earliest_ms: int | None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SeriesDiscovery:
        return cls(**data)


def endpoint_path_for_series(endpoint_family: str, symbol: str, extra: str) -> str:
    """Return canonical Bitfinex REST v2 relative URL path for a series."""
    if endpoint_family == "candles":
        if extra:
            # Funding candle: symbol=fUSD, extra=a30:p2:p30
            return f"/v2/candles/trade:1m:{symbol}:{extra}/hist"
        return f"/v2/candles/trade:1m:{symbol}/hist"
    if endpoint_family == "stats1":
        # extra: "long", "short", "funding.size", "credits.size", "credits.sym:tBTCUSD"
        if extra in {"long", "short"}:
            return f"/v2/stats1/pos.size:1m:{symbol}:{extra}/hist"
        if extra in {"funding.size", "credits.size"}:
            return f"/v2/stats1/{extra}:1m:{symbol}/hist"
        if extra.startswith("credits.sym:"):
            pair_sym = extra.split(":", 1)[1]
            return f"/v2/stats1/credits.size.sym:1m:{symbol}:{pair_sym}/hist"
        raise ValueError(f"Unknown stats1 extra descriptor: {extra}")
    if endpoint_family == "funding_stats":
        return f"/v2/funding/stats/{symbol}/hist"
    if endpoint_family == "liquidations":
        return "/v2/liquidations/hist"
    raise ValueError(f"Unknown endpoint family: {endpoint_family}")


def fetch_futures_symbol_set(client: JsonFetcher) -> set[str]:
    """Fetch Bitfinex derivatives/futures pair names to exclude from spot/margin liquidations."""
    payload = client.get_json("conf", "/v2/conf/pub:list:pair:futures")
    if isinstance(payload, list) and payload and isinstance(payload[0], list):
        raw_list = payload[0]
    else:
        raw_list = payload
    result: set[str] = set()
    for sym in raw_list or []:
        s = str(sym)
        result.add(s)
        if not s.startswith("t"):
            result.add(f"t{s}")
    return result


def _require_list(rows: object, path: str) -> list:
    if not isinstance(rows, list):
        raise ValueError(f"Expected list response from {path}, got {type(rows).__name__}")
    return rows


def _probe_forward_start(
    client: JsonFetcher, bucket: str, path: str, start_floor_ms: int
) -> int | None:
    rows = _require_list(
        client.get_json(bucket, path, {"sort": 1, "start": start_floor_ms, "limit": 1}),
        path,
    )
    if not rows:
        return None
    return max(start_floor_ms, int(rows[0][0]))


def _probe_funding_stats_start(
    client: JsonFetcher, path: str, start_floor_ms: int, end_ms: int
) -> int | None:
    if start_floor_ms >= end_ms:
        return None

    def probe(cursor: int) -> list[int]:
        rows = _require_list(
            client.get_json("funding_stats", path, {"end": cursor, "limit": 250}),
            path,
        )
        timestamps = [int(row[0]) for row in rows]
        if any(ts > cursor for ts in timestamps):
            raise ValueError(f"Funding discovery page exceeded its end cursor {cursor}: {path}")
        return [ts for ts in timestamps if ts >= start_floor_ms]

    first_end = min(end_ms - 1, start_floor_ms + 10 * DAY_MS)
    observed = probe(first_end)
    if not observed and first_end < end_ms - 1:
        # Find a small window near delayed launches before walking the actual older pages.
        observed = probe(end_ms - 1)
        if observed:
            lo, hi = first_end, min(observed)
            while hi - lo > DAY_MS:
                mid = (lo + hi) // 2
                earlier = probe(mid)
                if earlier:
                    observed = earlier
                    hi = min(earlier)
                else:
                    lo = mid
    if not observed:
        return None
    oldest = min(observed)
    while oldest > start_floor_ms:
        earlier = probe(oldest - 1)
        if not earlier:
            break
        oldest = min(earlier)
    return max(start_floor_ms, (oldest // DAY_MS) * DAY_MS)


def discover_all_series_starts(
    client: JsonFetcher,
    start_floor_ms: int = START_2021_MS,
    end_ms: int | None = None,
) -> dict[str, SeriesDiscovery]:
    """Probe effective start timestamps for all pairs, funding currencies, and liquidations."""
    effective_end = end_ms if end_ms is not None else int(time.time() * 1000)
    discoveries: dict[str, SeriesDiscovery] = {}

    for pair in TRADING_PAIRS:
        path = endpoint_path_for_series("candles", pair.symbol, "")
        earliest = _probe_forward_start(client, "candles", path, start_floor_ms)
        sid = f"ohlcv:{pair.symbol}"
        discoveries[sid] = SeriesDiscovery(sid, "candles", "candles", pair.symbol, "", earliest)

        if pair.margin_eligible:
            for side in ("long", "short"):
                spath = endpoint_path_for_series("stats1", pair.symbol, side)
                s_earliest = _probe_forward_start(client, "stats1", spath, start_floor_ms)
                ssid = f"pos:{pair.symbol}:{side}"
                discoveries[ssid] = SeriesDiscovery(
                    ssid, "stats1", "stats1", pair.symbol, side, s_earliest
                )

    for fc in FUNDING_CURRENCIES:
        for agg in FUNDING_AGGREGATIONS:
            fpath = endpoint_path_for_series("candles", fc, agg.key_suffix)
            earliest = _probe_forward_start(client, "candles", fpath, start_floor_ms)
            sid = f"frate:{fc}:{agg.slug}"
            discoveries[sid] = SeriesDiscovery(
                sid, "candles", "candles", fc, agg.key_suffix, earliest
            )

        for key in ("funding.size", "credits.size"):
            kpath = endpoint_path_for_series("stats1", fc, key)
            k_earliest = _probe_forward_start(client, "stats1", kpath, start_floor_ms)
            ksid = f"fmetric:{fc}:{key}"
            discoveries[ksid] = SeriesDiscovery(ksid, "stats1", "stats1", fc, key, k_earliest)

        hpath = endpoint_path_for_series("funding_stats", fc, "")
        h_earliest = _probe_funding_stats_start(client, hpath, start_floor_ms, effective_end)
        hsid = f"funding_stats:{fc}"
        discoveries[hsid] = SeriesDiscovery(
            hsid, "funding_stats", "funding_stats", fc, "", h_earliest
        )

    for fc, pair_sym in PAIR_CREDITS_COMBINATIONS:
        extra = f"credits.sym:{pair_sym}"
        cpath = endpoint_path_for_series("stats1", fc, extra)
        c_earliest = _probe_forward_start(client, "stats1", cpath, start_floor_ms)
        csid = f"fcred:{fc}:{pair_sym}"
        discoveries[csid] = SeriesDiscovery(csid, "stats1", "stats1", fc, extra, c_earliest)

    discoveries["liquidations:global"] = SeriesDiscovery(
        "liquidations:global",
        "liquidations",
        "liquidations",
        "global",
        "",
        start_floor_ms,
    )
    return discoveries
