import importlib.util
from pathlib import Path

import pytest

from bfx_lakehouse.cleaner import clean_liquidations
from bfx_lakehouse.discovery import DAY_MS, _probe_funding_stats_start
from bfx_lakehouse.pagination import fetch_liquidations_forward


def _event(pos: int, timestamp: int) -> list:
    return ["pos", pos, timestamp, None, "tBTCUSD", -1.0, 100.0, None, 1, 1, None, None]


class Source:
    def __init__(self, pages: list[list]) -> None:
        self.pages = iter(pages)
        self.starts = []

    def get_json(self, bucket, path, params):
        self.starts.append(params.get("start"))
        return next(self.pages, [])


def test_liquidation_short_page_replays_last_millisecond_in_both_workers() -> None:
    def short_pages():
        return [[_event(1, 1), _event(2, 2)], [_event(3, 2)], [_event(2, 2)], []]

    provider = Source(short_pages())
    result = fetch_liquidations_forward(provider, 0, 10)
    assert [row[1] for row in result.rows] == [1, 2, 3]
    assert provider.starts == [0, 2, 2, 3]
    assert not result.overflow_timestamps_ms

    worker_path = Path(__file__).resolve().parents[1] / "kaggle_worker/worker_template.py"
    spec = importlib.util.spec_from_file_location("worker_template", worker_path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    provider = Source(short_pages())
    rows, overflows = worker._fetch_chunk(
        provider,
        {"endpoint_family": "liquidations", "start_ms": 0, "end_ms": 10,
         "symbol": "global", "bucket": "liquidations", "extra": ""},
    )
    assert [row[1] for row in rows] == [1, 2, 3]
    assert provider.starts == [0, 2, 2, 3]
    assert not overflows


def test_malformed_liquidation_is_rejected_before_checkpoint_or_assembly() -> None:
    bad = _event(1, 5)[:6]
    with pytest.raises(ValueError, match="Malformed liquidation"):
        fetch_liquidations_forward(Source([[bad]]), 0, 10)
    with pytest.raises(ValueError, match="Malformed liquidation"):
        clean_liquidations([bad])


def test_funding_discovery_checks_older_short_pages() -> None:
    class FundingSource:
        def get_json(self, bucket, path, params):
            for day in (8, 2):
                if params["end"] >= day * DAY_MS + 300_000:
                    return [[day * DAY_MS + 300_000]]
            return []

    start = _probe_funding_stats_start(FundingSource(), "/funding/stats/fUSD/hist", 0, 9 * DAY_MS)
    assert start == 2 * DAY_MS
