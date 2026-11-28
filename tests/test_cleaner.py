from bfx_lakehouse.cleaner import (
    clean_candles_1m,
    clean_funding_metrics_1m,
    clean_funding_stats_1h,
    clean_liquidations,
    clean_pair_credits_1m,
    clean_positions_1m,
)


def test_candle_outage_and_incomplete_chunk_stay_null_while_live_gap_ffills() -> None:
    t0 = 1609459200000
    m = 60_000
    # Bitfinex order: [MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]
    # Deliberate upstream anomaly at t0: high=99.0 < close=105.0 -> clamped to 105.0
    raw = [
        [t0, 100.0, 105.0, 99.0, 98.0, 10.0],
        [t0 + 4 * m, 110.0, 112.0, 113.0, 109.0, 5.0],
    ]
    alive_set = {t0, t0 + m, t0 + 3 * m, t0 + 4 * m}  # t0+2m is outage!
    coverage = [(t0, t0 + 3 * m), (t0 + 4 * m, t0 + 5 * m)]  # t0+3m not covered!

    res = clean_candles_1m(raw, t0, t0 + 4 * m, alive_set, coverage)
    d = res.table.to_pydict()
    assert res.anomalies["ohlc_clamped"] == 1
    assert d["bar_status"] == [0, 1, 2, 2, 0]
    assert d["is_filled"] == [False, True, False, False, False]
    # t0 clamped high == 105.0; t1 forward-filled from close=105.0 with volume=0.0
    assert d["high"][0] == 105.0
    assert d["open"][1] == 105.0 and d["close"][1] == 105.0 and d["volume"][1] == 0.0
    # t2 (outage) and t3 (incomplete coverage) are strictly NULL
    assert d["open"][2] is None and d["close"][2] is None and d["volume"][2] is None
    assert d["open"][3] is None and d["close"][3] is None and d["volume"][3] is None
    assert d["close"][4] == 112.0


def test_pair_credits_1m_marks_missing_ticks_as_missing_source_never_ffills() -> None:
    t0 = 1609459200000
    m = 60_000
    raw = [[t0, 500.0], [t0 + 2 * m, 520.0]]
    res = clean_pair_credits_1m(raw, t0, t0 + 2 * m, coverage_intervals=[(t0, t0 + 3 * m)])
    d = res.table.to_pydict()
    assert d["bar_status"] == [0, 2, 0]
    assert d["credits_size"] == [500.0, None, 520.0]


def test_dual_stream_positions_and_funding_metrics_preserve_observed_side() -> None:
    t0 = 1609459200000
    m = 60_000
    long_rows = [[t0, 100.0], [t0 + m, 110.0], [t0 + 2 * m, 120.0]]
    short_rows = [[t0 + 2 * m, 30.0]]  # short launched later!
    cov = [(t0, t0 + 3 * m)]
    pos_res = clean_positions_1m(long_rows, short_rows, t0 + 2 * m, cov, cov)
    pd = pos_res.table.to_pydict()
    assert pd["long_status"] == [0, 0, 0]
    assert pd["short_status"] == [2, 2, 0]
    assert pd["pos_long"] == [100.0, 110.0, 120.0]
    assert pd["pos_short"] == [None, None, 30.0]
    assert pd["long_short_ratio"] == [None, None, 4.0]

    f_rows = [[t0, 1000.0], [t0 + m, 0.0]]
    c_rows = [[t0, 250.0], [t0 + m, 10.0]]
    fm_res = clean_funding_metrics_1m(f_rows, c_rows, t0 + m, cov, cov)
    fd = fm_res.table.to_pydict()
    assert fd["utilization_ratio"] == [0.25, None]  # zero funding_size -> null ratio


def test_funding_stats_1h_snaps_to_05_00_and_marks_missing_hours_null() -> None:
    h0 = 1609459500000  # 2021-01-01 00:05:00.000 UTC
    h2 = h0 + 2 * 3_600_000
    raw = [
        [h0 + 12_000, None, None, 1e-6, 15.0, None, None, 1000.0, 800.0, None, None, 50.0],
        # h1 intentionally skipped!
        [h2, None, None, 2e-6, 20.0, None, None, 1100.0, 900.0, None, None, 60.0],
    ]
    res = clean_funding_stats_1h(raw, h2, coverage_intervals=[(h0 - 300_000, h2 + 300_000)])
    d = res.table.to_pydict()
    assert d["row_status"] == [0, 2, 0]
    assert d["ts_utc"][0].timestamp() * 1000 == h0
    assert d["source_ts_utc"][0].timestamp() * 1000 == h0 + 12_000
    assert d["frr_daily"][0] == 1e-6 * 365.0
    assert d["frr_apr"][0] == 1e-6 * 365.0 * 365.0
    assert d["frr_raw"][1] is None and d["source_ts_utc"][1] is None


def test_funding_stats_1h_allows_nullable_secondary_fields() -> None:
    h0 = 1609459500000
    raw = [[h0, None, None, 1e-6, 15.0, None, None, 1000.0, 800.0, None, None, None]]
    res = clean_funding_stats_1h(raw, h0, coverage_intervals=[(h0 - 300_000, h0 + 300_000)])
    d = res.table.to_pydict()
    assert d["row_status"] == [0]
    assert d["funding_amount"] == [1000.0]
    assert d["funding_below_threshold"] == [None]



def test_liquidations_full_lifecycle_dedup_with_none_price() -> None:
    raw = [
        ["pos", 10, 5000, None, "tBTCF0:USTF0", 1.0, 50000.0, None, 1, 1, None, 49000.0],
        ["pos", 11, 5000, None, "tBTCUSD", 1.5, 30000.0, None, 0, 0, None, None],
        ["pos", 11, 5000, None, "tBTCUSD", 1.5, 30000.0, None, 0, 0, None, None],  # exact dup
        ["pos", 11, 5000, None, "tBTCUSD", 1.5, 30000.0, None, 1, 1, None, 29500.0],
        ["pos", 12, 4000, None, "tIOTUSD", -200.0, 0.4, None, 1, 1, None, 0.42],
    ]
    res = clean_liquidations(
        raw,
        futures_symbols={"tBTCF0:USTF0"},
        target_symbols={"tBTCUSD"},
    )
    d = res.table.to_pydict()
    assert d["symbol"] == ["tIOTUSD", "tBTCF0:USTF0", "tBTCUSD", "tBTCUSD"]
    assert d["is_target_pair"] == [False, False, True, True]
    assert d["is_futures"] == [False, True, False, False]
    assert d["side"] == ["short", "long", "long", "long"]
    assert d["abs_amount"] == [200.0, 1.0, 1.5, 1.5]
    assert d["price_acquired"] == [0.42, 49000.0, None, 29500.0]
    assert res.anomalies["duplicates_dropped"] == 1


def test_malformed_candle_marks_missing_source_and_outage_resets_prev_close() -> None:
    t0 = 1609459200000
    m = 60_000
    raw = [
        [t0, 100.0, 101.0, 102.0, 99.0, 1.0],
        # Malformed print at t0 + m (null close): MUST stay missing_source (2), NEVER 1!
        [t0 + m, 100.0, None, 102.0, 99.0, 5.0],
        # t0 + 2m: gap after missing_source MUST NOT forward-fill across broken minute!
        [t0 + 3 * m, 105.0, 106.0, 107.0, 104.0, 2.0],
    ]
    alive_set = {t0, t0 + m, t0 + 2 * m, t0 + 3 * m}
    coverage = [(t0, t0 + 4 * m)]
    res = clean_candles_1m(raw, t0, t0 + 3 * m, alive_set, coverage)
    d = res.table.to_pydict()
    assert res.anomalies["non_finite_skipped"] == 1
    assert d["bar_status"] == [0, 2, 2, 0]
    assert d["is_filled"] == [False, False, False, False]
    assert d["volume"] == [1.0, None, None, 2.0]
