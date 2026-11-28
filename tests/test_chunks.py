from pathlib import Path

from bfx_lakehouse.checkpoint import (
    read_completed_chunk_metadata,
    read_raw_chunk_parquet,
    write_raw_chunk_parquet,
)
from bfx_lakehouse.chunks import (
    DEFAULT_SLICE_DAYS,
    build_chunk_manifest,
    build_kaggle_batch,
    select_next_chunk,
)
from bfx_lakehouse.discovery import (
    SeriesDiscovery,
    discover_all_series_starts,
    fetch_futures_symbol_set,
)


def test_chunk_priority_and_bucket_switching_and_kaggle_batch() -> None:
    discoveries = {
        "liquidations:global": SeriesDiscovery(
            "liquidations:global", "liquidations", "liquidations", "global", "", 1609459200000
        ),
        "ohlcv:tSOLBTC": SeriesDiscovery(
            "ohlcv:tSOLBTC", "candles", "candles", "tSOLBTC", "", 1633348200000
        ),
        "pos:tBTCUSD:long": SeriesDiscovery(
            "pos:tBTCUSD:long", "stats1", "stats1", "tBTCUSD", "long", 1609459200000
        ),
    }
    end_ms = 1609459200000 + 60 * 86400 * 1000  # 60d into 2021 (tSOLBTC starts later -> 0 chunks)
    chunks = build_chunk_manifest(discoveries, end_ms=end_ms)
    assert all(c.series_id != "ohlcv:tSOLBTC" for c in chunks)

    first = select_next_chunk(chunks, completed_ids=set(), leased_ids=set(), blocked_buckets=set())
    assert first is not None and first.bucket == "liquidations"

    switched = select_next_chunk(chunks, set(), set(), blocked_buckets={"liquidations"})
    assert switched is not None and switched.bucket == "stats1"

    batch = build_kaggle_batch(
        chunks, completed_ids=set(), leased_ids=set(), max_estimated_minutes=18.0
    )
    assert len(batch) >= 1


def test_raw_chunk_parquet_and_meta_roundtrip(tmp_path: Path) -> None:
    discoveries = {
        "ohlcv:tBTCUSD": SeriesDiscovery(
            "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 1609459200000
        ),
    }
    chunk = build_chunk_manifest(discoveries, end_ms=1609459200000 + 86400_000)[0]
    rows = [[1609459200000, 29000.0, 29010.0, 29020.0, 28990.0, 12.5]]
    pq_path, meta_path = write_raw_chunk_parquet(chunk, rows, tmp_path)
    assert pq_path.exists() and meta_path.exists()

    metas = read_completed_chunk_metadata(tmp_path)
    assert chunk.chunk_id in metas
    assert metas[chunk.chunk_id]["status"] == "COMPLETE"
    assert metas[chunk.chunk_id]["row_count"] == 1
    assert read_raw_chunk_parquet(pq_path, expected_sha256=metas[chunk.chunk_id]["sha256"]) == rows


def test_empty_chunk_still_records_complete_metadata(tmp_path: Path) -> None:
    discoveries = {
        "liquidations:global": SeriesDiscovery(
            "liquidations:global", "liquidations", "liquidations", "global", "", 1609459200000
        ),
    }
    chunk = build_chunk_manifest(discoveries, end_ms=1609459200000 + 86400_000)[0]
    pq_path, meta_path = write_raw_chunk_parquet(chunk, [], tmp_path)
    metas = read_completed_chunk_metadata(tmp_path)
    assert metas[chunk.chunk_id]["row_count"] == 0
    assert metas[chunk.chunk_id]["status"] == "COMPLETE"
    assert read_raw_chunk_parquet(pq_path) == []


def test_discovery_finds_starts_and_futures_set() -> None:
    class StubClient:
        def get_json(self, bucket: str, path: str, params: dict | None = None):
            if path.endswith("pub:list:pair:futures"):
                return [["BTCF0:USTF0", "ETHF0:USTF0"]]
            if "/funding/stats/fSOL/" in path:
                end = int((params or {}).get("end", 0))
                # fSOL launched at day 150 (1609459200000 + 150*86400_000)
                launch = 1609459200000 + 150 * 86400_000
                if end >= launch:
                    return [[end - 60000, None, None, 1e-6], [launch, None, None, 1e-6]]
                return []
            if "/funding/stats/" in path:
                return (
                    [[1609459500000, None, None, 1e-6]]
                    if int((params or {})["end"]) >= 1609459500000 else []
                )
            if "tUDCUST" in path:
                return [[1609464660000, 1.0, 1.0, 1.0, 1.0, 2.0]]
            if "a120:p2:p120" in path:
                return [[1682354280000, 1e-4, 1e-4, 1e-4, 1e-4, 100.0]]
            return [[1609459200000, 1.0]]

    client = StubClient()
    fset = fetch_futures_symbol_set(client)
    assert "tBTCF0:USTF0" in fset
    assert "BTCF0:USTF0" in fset

    disc = discover_all_series_starts(
        client, start_floor_ms=1609459200000, end_ms=1609459200000 + 365 * 86400_000
    )
    assert "pos:tUDCUST:long" not in disc
    assert disc["ohlcv:tUDCUST"].earliest_ms == 1609464660000
    assert disc["funding_stats:fSOL"].earliest_ms is not None
    assert disc["funding_stats:fSOL"].earliest_ms <= 1609459200000 + 150 * 86400_000


def test_probe_funding_stats_start_preserves_jan_01_when_full_250_hours() -> None:
    t0 = 1609459200000
    h = 3_600_000

    class HourlyClient:
        def get_json(self, bucket: str, path: str, params: dict | None = None):
            if path.endswith("pub:list:pair:futures"):
                return [[]]
            if "/funding/stats/" in path:
                end = int((params or {})["end"])
                # Exact hourly :05:00 rows from t0 + 300s upward, returning latest 250 <= end
                first_slot = t0 + 300_000
                slots = list(range(first_slot, end + 1, h))
                return [[ts, None, None, 1e-6] for ts in reversed(slots[-250:])]
            return [[t0, 1.0]]

    disc = discover_all_series_starts(
        HourlyClient(), start_floor_ms=t0, end_ms=t0 + 60 * 86400_000
    )
    assert disc["funding_stats:fUSD"].earliest_ms == t0
    assert DEFAULT_SLICE_DAYS["liquidations"] <= 2


def test_list_checkpoint_assets_raises_on_api_error_and_caches_etag(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import pytest

    from bfx_lakehouse.checkpoint import (
        CheckpointPoller,
        list_checkpoint_assets,
        upload_checkpoint_files,
    )

    # 1. Quota / HTTP error MUST raise RuntimeError, NEVER return empty set!
    def fail_run(cmd, **_):
        return SimpleNamespace(returncode=1, stdout="", stderr="API rate limit exceeded")

    monkeypatch.setattr("bfx_lakehouse.checkpoint.subprocess.run", fail_run)
    monkeypatch.setattr("bfx_lakehouse.checkpoint.time.sleep", lambda _seconds: None)
    with pytest.raises(RuntimeError, match="rate limit|Failed"):
        list_checkpoint_assets("wip-bunker-42/repo", "checkpoints-v1")

    # 2. Poller uses ETag -> 304 reuses cached assets & shard upload sends .meta.json AFTER .parquet
    calls: list[list[str]] = []
    etag_step = 0

    def poller_run(cmd, **_):
        nonlocal etag_step
        calls.append(cmd)
        s = " ".join(cmd)
        if "releases/tags/" in s:
            return SimpleNamespace(returncode=0, stdout="42\n", stderr="")
        if "/assets" in s:
            if any("If-None-Match" in str(a) for a in cmd):
                return SimpleNamespace(
                    returncode=1,
                    stdout="HTTP/2.0 304 Not Modified\r\netag: \"e1\"\r\n\r\n",
                    stderr="",
                )
            etag_step += 1
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    'HTTP/2.0 200 OK\r\netag: "e1"\r\n\r\n'
                    '[{"name": "c1.parquet"}, {"name": "c1.meta.json"}]'
                ),
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("bfx_lakehouse.checkpoint.subprocess.run", poller_run)
    poller = CheckpointPoller("wip-bunker-42/repo", "checkpoints-v1", target_chunk_ids=["c1"])
    a1 = poller.poll()
    a2 = poller.poll()
    assert a1 == {"c1.parquet", "c1.meta.json"}
    assert a2 == {"c1.parquet", "c1.meta.json"}
    assert etag_step == 1  # second poll hit 304 without re-downloading!

    # Upload order: data (.parquet) uploaded in separate call BEFORE .meta.json receipt
    pq_file = tmp_path / "c1.parquet"
    meta_file = tmp_path / "c1.meta.json"
    pq_file.write_bytes(b"pq")
    meta_file.write_text("{}", encoding="utf-8")
    upload_cmds: list[list[str]] = []
    monkeypatch.setattr(
        "bfx_lakehouse.checkpoint._run_gh", lambda args: upload_cmds.append(args) or ""
    )
    upload_checkpoint_files(
        "wip-bunker-42/repo", "checkpoints-v1", [meta_file, pq_file], chunk_id="c1"
    )
    assert len(upload_cmds) == 2
    assert str(pq_file) in upload_cmds[0] and str(meta_file) not in upload_cmds[0]
    assert str(meta_file) in upload_cmds[1]
