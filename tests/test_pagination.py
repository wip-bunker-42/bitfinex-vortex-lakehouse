from bfx_lakehouse.pagination import (
    fetch_forward_candles_or_stats,
    fetch_funding_stats_reverse,
    fetch_liquidations_forward,
)


class StubClient:
    def __init__(self, handler):
        self.handler = handler
        self.requests: list[tuple[str, str, dict]] = []

    def get_json(self, bucket: str, path: str, params: dict | None = None):
        self.requests.append((bucket, path, dict(params or {})))
        return self.handler(bucket, path, params or {})


def test_stops_before_sending_when_start_gte_end() -> None:
    client = StubClient(lambda *_: [])
    assert fetch_forward_candles_or_stats(client, "candles", "/p", 1000, 1000) == []
    assert fetch_forward_candles_or_stats(client, "candles", "/p", 2000, 1000) == []
    assert client.requests == []


def test_continues_past_partial_page_until_empty_or_end() -> None:
    pages = [
        [[1000, 1.0], [2000, 2.0]],  # len=2 < limit=5 — MUST continue!
        [[5000, 5.0]],
        [],
    ]
    client = StubClient(lambda *_: pages.pop(0))
    rows = fetch_forward_candles_or_stats(client, "candles", "/p", 1000, 10000, limit=5)
    assert [r[0] for r in rows] == [1000, 2000, 5000]
    assert client.requests[1][2]["start"] == 2001
    assert client.requests[2][2]["start"] == 5001


def test_liquidations_same_ms_boundary_overlap_and_none_price() -> None:
    def handler(_b, _p, params):
        s = params["start"]
        if s == 1000:
            return [
                [["pos", 1, 4000, None, "tBTCUSD", 1.0, 30000.0, None, 0, 0, None, None]],
                [["pos", 10, 4500, None, "tBTCUSD", 0.5, 30000.0, None, 1, 1, None, 29950.0]],
                [["pos", 2, 5000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, 29900.0]],
            ]
        if s == 5000:
            return [
                [["pos", 2, 5000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, 29900.0]],
                [["pos", 3, 5000, None, "tETHUSD", -3.0, 1000.0, None, 0, 0, None, None]],
            ]
        return []

    client = StubClient(handler)
    res = fetch_liquidations_forward(client, 1000, 9000, limit=3)
    assert len(res.rows) == 4
    assert res.ms_overflow_warnings == 0
    assert client.requests[1][2]["start"] == 5000
    assert client.requests[2][2]["start"] == 5000
    assert client.requests[3][2]["start"] == 5001


def test_liquidations_same_ms_full_page_overflow_advances_plus_1ms() -> None:
    pages = [
        [
            [["pos", 1, 5000, None, "tBTCUSD", 1.0, 30000.0, None, 0, 0, None, None]],
            [["pos", 2, 5000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, None]],
        ],
        [],
    ]
    client = StubClient(lambda *_: pages.pop(0))
    res = fetch_liquidations_forward(client, 1000, 9000, limit=2)
    assert res.ms_overflow_warnings == 1
    assert client.requests[1][2]["start"] == 5001


def test_funding_stats_reverse_end_pagination() -> None:
    pages = [
        [[8000, None, None, 1e-6], [5000, None, None, 2e-6]],
        [[2000, None, None, 3e-6]],
        [],
    ]
    client = StubClient(lambda *_: pages.pop(0))
    rows = fetch_funding_stats_reverse(client, "/v2/funding/stats/fUSD/hist", 1500, 9000, limit=5)
    assert [r[0] for r in rows] == [8000, 5000, 2000]
    assert client.requests[1][2]["end"] == 4999
    assert client.requests[2][2]["end"] == 1999


def test_liquidations_min_ts_below_cursor_max_ts_eq_cursor_does_not_loop() -> None:
    calls = 0

    def handler(_b, _p, params):
        nonlocal calls
        calls += 1
        assert calls <= 3, "Infinite loop detected in liquidation pagination"
        if params["start"] == 5000:
            return [
                [["pos", 1, 4999, None, "tBTCUSD", 1.0, 30000.0, None, 1, 1, None, None]],
                [["pos", 2, 5000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, None]],
            ]
        return []

    client = StubClient(handler)
    res = fetch_liquidations_forward(client, 5000, 9000, limit=2)
    assert res.ms_overflow_warnings == 1
    assert res.overflow_timestamps_ms == [5000]
    assert client.requests[1][2]["start"] == 5001


def test_paginators_reject_non_list_json_payloads() -> None:
    import pytest

    for bad_payload in ({}, False, "error", 123):
        bad_client = StubClient(lambda *_a, p=bad_payload: p)
        with pytest.raises(ValueError, match="Expected list"):
            fetch_forward_candles_or_stats(bad_client, "candles", "/p", 1000, 5000)
        with pytest.raises(ValueError, match="Expected list"):
            fetch_funding_stats_reverse(bad_client, "/v2/funding/stats/fUSD/hist", 1000, 5000)
        with pytest.raises(ValueError, match="Expected list"):
            fetch_liquidations_forward(bad_client, 1000, 5000)


def test_forward_paginator_saves_incremental_page_progress_before_interruption() -> None:
    import pytest

    from bfx_lakehouse.http_client import BucketRateLimitedError

    pages = iter([[[1000, 1.0], [2000, 2.0]], BucketRateLimitedError("candles", 429, "limit")])

    class FlakyClient:
        def get_json(self, *_a, **_kw):
            nxt = next(pages)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    saved_pages: list[tuple[list[list], int]] = []
    with pytest.raises(BucketRateLimitedError):
        fetch_forward_candles_or_stats(
            FlakyClient(),
            "candles",
            "/p",
            1000,
            10000,
            on_page=lambda rows, cursor: saved_pages.append((list(rows), cursor)),
        )
    assert len(saved_pages) == 1
    assert [r[0] for r in saved_pages[0][0]] == [1000, 2000]
    assert saved_pages[0][1] == 2001
