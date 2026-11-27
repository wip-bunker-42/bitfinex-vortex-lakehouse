from bfx_lakehouse.heartbeat import (
    build_exchange_heartbeat,
    covered_minutes_from_chunks,
    is_minute_covered,
)


def test_heartbeat_distinguishes_live_vs_outage() -> None:
    t0 = 1609459200000
    t1 = t0 + 60_000  # Only fUSD stats1 alive -> exchange STILL alive!
    t2 = t0 + 120_000  # Zero candle & zero stats1 signals -> outage!
    hb = build_exchange_heartbeat(
        t0,
        t2,
        observed_candle_ts_by_sym={"tBTCUSD": {t0}},
        observed_stats1_ts_by_key={"funding.size:fUSD": {t1}},
    )
    assert hb["exchange_alive"].to_pylist() == [True, True, False]
    assert hb["candle_signals"].to_pylist() == [1, 0, 0]
    assert hb["stats_signals"].to_pylist() == [0, 1, 0]


def test_coverage_intervals_only_accept_complete_chunks() -> None:
    metas = [
        {
            "series_id": "ohlcv:tBTCUSD",
            "status": "COMPLETE",
            "start_ms": 0,
            "end_ms": 120_000,
        },
        {
            "series_id": "ohlcv:tBTCUSD",
            "status": "INCOMPLETE",
            "start_ms": 120_000,
            "end_ms": 240_000,
        },
        {
            "series_id": "ohlcv:tBTCUSD",
            "status": "COMPLETE",
            "start_ms": 120_000,
            "end_ms": 180_000,
        },
    ]
    # Wait: adjacent COMPLETE [0, 120_000) and [120_000, 180_000) merge cleanly; 180_000 is outside
    ivs = covered_minutes_from_chunks(metas, "ohlcv:tBTCUSD")
    assert ivs == [(0, 180_000)]
    assert is_minute_covered(60_000, ivs) is True
    assert is_minute_covered(120_000, ivs) is True
    assert is_minute_covered(180_000, ivs) is False
