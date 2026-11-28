import json
from pathlib import Path

from bfx_lakehouse.catalog import START_2021_MS
from bfx_lakehouse.cli import main
from bfx_lakehouse.vortex_io import read_vortex_table


def test_end_to_end_discover_worker_build_and_dry_sync(tmp_path: Path, monkeypatch) -> None:
    import shutil

    import pytest

    t0 = START_2021_MS
    t1 = t0 + 60_000
    t2 = t0 + 120_000
    t3 = t0 + 180_000
    transient_empty = False

    class FakeClient:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def is_bucket_blocked(self, _: str) -> bool:
            return False

        def mark_bucket_blocked(self, _: str) -> None:
            pass

        def get_json(self, bucket: str, path: str, params: dict | None = None):
            p = dict(params or {})
            if path.endswith("pub:list:pair:futures"):
                return [["BTCF0:USTF0"]]
            if "/v2/candles/" in path:
                if transient_empty and path.endswith(":tBTCUSD/hist"):
                    return []
                # Start probe (limit=1) or fetch
                if p.get("limit") == 1:
                    return [[t0, 100.0, 101.0, 102.0, 99.0, 5.0]]
                s = int(p.get("start", t0))
                rows = [
                    [t0, 100.0, 101.0, 102.0, 99.0, 5.0],
                    [t1, 101.0, 102.0, 103.0, 100.0, 2.0],
                    [t2, 102.0, 103.0, 104.0, 101.0, 3.0],
                    [t3, 103.0, 104.0, 105.0, 102.0, 4.0],
                ]
                return [r for r in rows if s <= r[0] <= int(p.get("end", t3))]
            if "/v2/stats1/" in path:
                if p.get("limit") == 1:
                    return [[t0, 50.0]]
                s = int(p.get("start", t0))
                rows = [[t0, 50.0], [t1, 51.0], [t2, 52.0], [t3, 53.0]]
                return [r for r in rows if s <= r[0] <= int(p.get("end", t3))]
            if "/v2/funding/stats/" in path:
                end = int(p.get("end", t3))
                h0 = t0 + 300_000
                if end >= h0:
                    return [
                        [h0, None, None, 1e-6, 10.0, None, None, 1000.0, 500.0, None, None, 20.0]
                    ]
                return []
            if "/v2/liquidations/hist" in path:
                s = int(p.get("start", t0))
                rows = [
                    [
                        [
                            "pos",
                            1,
                            t0 + 1000,
                            None,
                            "tBTCF0:USTF0",
                            1.0,
                            30000.0,
                            None,
                            1,
                            1,
                            None,
                            29000.0,
                        ]
                    ],
                    [["pos", 2, t0 + 2000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, None]],
                    [
                        [
                            "pos",
                            3,
                            t2 + 2000,
                            None,
                            "tETHUSD",
                            -4.0,
                            1000.0,
                            None,
                            0,
                            0,
                            None,
                            1010.0,
                        ]
                    ],
                    [["pos", 4, t3 + 59_999, None, "tBTCUSD", 1, 1, None, 0, 0, None, None]],
                    [["pos", 5, t3 + 60_000, None, "tBTCUSD", 1, 1, None, 0, 0, None, None]],
                    [["pos", 6, t3 + 60_001, None, "tBTCUSD", 1, 1, None, 0, 0, None, None]],
                ]
                return [r for r in rows if s <= r[0][2] <= int(p.get("end", t3 + 5000))]
            return []

    monkeypatch.setattr("bfx_lakehouse.cli.BitfinexClient", FakeClient)

    disc_dir = tmp_path / "disc"
    main(["discover", "--start-utc", str(t0), "--end-utc", str(t2), "--out-dir", str(disc_dir)])
    assert (disc_dir / "discovery.json").exists()

    manifest_file = tmp_path / "tasks_manifest.json"
    main(
        [
            "plan-backfill",
            "--discovery",
            str(disc_dir / "discovery.json"),
            "--end-utc",
            str(t2 + 1),
            "--out",
            str(manifest_file),
        ]
    )
    raw_dir = tmp_path / "raw"
    main(["run-worker", "--manifest", str(manifest_file), "--out-dir", str(raw_dir)])
    res = json.loads((raw_dir / "worker_result.json").read_text(encoding="utf-8"))
    assert res["outcome"] == "done" and len(res["completed"]) > 0

    staging = tmp_path / "staging"
    main(
        [
            "build-lakehouse",
            "--raw-dir",
            str(raw_dir),
            "--discovery-json",
            str(disc_dir / "discovery.json"),
            "--futures-json",
            str(disc_dir / "futures_symbols.json"),
            "--out-dir",
            str(staging),
            "--end-utc",
            str(t2),
        ]
    )
    btc_2021 = read_vortex_table(staging / "data/ohlcv_1m/tBTCUSD/2021.vortex")
    assert btc_2021.num_rows == 3
    liq_2021 = read_vortex_table(staging / "data/liquidations/2021.vortex")
    assert liq_2021["symbol"].to_pylist() == ["tBTCF0:USTF0", "tBTCUSD"]
    assert liq_2021["is_futures"].to_pylist() == [True, False]

    # Incremental sync dry-run into t3 without hitting real Kaggle CLI
    monkeypatch.setattr("bfx_lakehouse.cli.floor_completed_minute_ms", lambda *_: t3)
    sync_state = tmp_path / "sync_state.json"
    sync_state.write_text(json.dumps({"last_successful_sync_ms": 0}), encoding="utf-8")
    prev_manifest = tmp_path / "prev_manifest.json"
    prev_manifest.write_text(
        (staging / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    rejected = tmp_path / "rejected"
    shutil.copytree(staging, rejected)
    transient_empty = True
    with pytest.raises(RuntimeError, match="dropped .* prior bar_status observation"):
        main([
            "incremental-sync", "--sync-state", str(sync_state),
            "--prev-manifest", str(prev_manifest), "--staging-dir", str(rejected),
            "--force", "--skip-download", "--dry-run",
        ])
    transient_empty = False

    main(
        [
            "incremental-sync",
            "--sync-state",
            str(sync_state),
            "--prev-manifest",
            str(prev_manifest),
            "--staging-dir",
            str(staging),
            "--force",
            "--skip-download",
            "--dry-run",
        ]
    )
    btc_updated = read_vortex_table(staging / "data/ohlcv_1m/tBTCUSD/2021.vortex")
    assert btc_updated.num_rows == 4
    liq_updated = read_vortex_table(staging / "data/liquidations/2021.vortex")
    assert liq_updated["symbol"].to_pylist() == ["tBTCF0:USTF0", "tBTCUSD", "tETHUSD", "tBTCUSD"]
    assert liq_updated["pos_id"].to_pylist() == [1, 2, 3, 4]
    updated = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    assert updated["collection_end_exclusive_ms"] == t3 + 60_000


def test_completed_ids_requires_parquet_and_download_raises_on_error(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import pytest

    from bfx_lakehouse.checkpoint import download_checkpoint_assets
    from bfx_lakehouse.cli import _completed_ids_from_assets

    assets = {"c1.meta.json", "c1.parquet", "c2.meta.json"}
    assert _completed_ids_from_assets(assets) == {"c1"}

    def fake_run(cmd, **_):
        if "download" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="network error")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("bfx_lakehouse.checkpoint.subprocess.run", fake_run)
    with pytest.raises(RuntimeError):
        download_checkpoint_assets("wip-bunker-42/repo", "checkpoints-v1", tmp_path)


def test_incremental_sync_checks_prior_year_sha256_and_fetches_60s_snap_slack(
    tmp_path: Path, monkeypatch
) -> None:
    import pyarrow as pa
    import pytest

    from bfx_lakehouse.manifest import build_dataset_manifest
    from bfx_lakehouse.pagination import fetch_funding_stats_reverse
    from bfx_lakehouse.vortex_io import write_vortex_compact

    staging = tmp_path / "staging"
    t25 = 1735689600000  # 2025-01-01 00:00:00Z
    h_prev = 1767268800000 + 300_000  # 2026-01-01 12:05:00Z
    h_snap_source = h_prev - 3_600_000 - 15_000  # 11:04:45Z (snaps to 11:05:00Z!)
    h_cur = h_prev + 3_600_000  # 13:05:00Z

    tbl_25 = pa.table(
        {
            "ts_utc": pa.array([t25], type=pa.timestamp("ms", tz="UTC")),
            "open": pa.array([90000.0], type=pa.float64()),
            "high": pa.array([90000.0], type=pa.float64()),
            "low": pa.array([90000.0], type=pa.float64()),
            "close": pa.array([90000.0], type=pa.float64()),
            "volume": pa.array([1.0], type=pa.float64()),
            "bar_status": pa.array([0], type=pa.int8()),
            "is_filled": pa.array([False], type=pa.bool_()),
        }
    )
    write_vortex_compact(tbl_25, staging / "data/ohlcv_1m/tBTCUSD/2025.vortex")
    prev_manifest = build_dataset_manifest(staging, target_end_ms=h_prev, version_label="v1")
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(prev_manifest), encoding="utf-8")
    sync_state = tmp_path / "state.json"
    sync_state.write_text(json.dumps({"last_successful_sync_ms": 0}), encoding="utf-8")

    # Tamper 2025 immutable partition -> incremental-sync MUST fail pre-check!
    tampered = pa.table(
        {
            "ts_utc": pa.array([t25 + 60_000], type=pa.timestamp("ms", tz="UTC")),
            "open": pa.array([90000.0], type=pa.float64()),
            "high": pa.array([90000.0], type=pa.float64()),
            "low": pa.array([90000.0], type=pa.float64()),
            "close": pa.array([90000.0], type=pa.float64()),
            "volume": pa.array([1.0], type=pa.float64()),
            "bar_status": pa.array([0], type=pa.int8()),
            "is_filled": pa.array([False], type=pa.bool_()),
        }
    )
    write_vortex_compact(tampered, staging / "data/ohlcv_1m/tBTCUSD/2025.vortex")
    monkeypatch.setattr("bfx_lakehouse.cli.floor_completed_minute_ms", lambda *_: h_cur)
    with pytest.raises(RuntimeError, match="SHA256"):
        main(
            [
                "incremental-sync",
                "--sync-state",
                str(sync_state),
                "--prev-manifest",
                str(prev_path),
                "--staging-dir",
                str(staging),
                "--force",
                "--skip-download",
                "--dry-run",
            ]
        )

    # Now verify funding_stats fetch start includes -60s slack so 11:04:45Z is NOT missed
    captured_fstats_starts: list[int] = []

    class SnapClient:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def get_json(self, bucket: str, path: str, params: dict | None = None):
            if path.endswith("pub:list:pair:futures"):
                return [[]]
            if "/funding/stats/" in path:
                rows = [
                    [h_cur, None, None, 1e-6, 10.0, None, None, 100.0, 50.0, None, None, 5.0],
                    [h_prev, None, None, 1e-6, 10.0, None, None, 100.0, 50.0, None, None, 5.0],
                    [
                        h_snap_source,
                        None,
                        None,
                        1e-6,
                        10.0,
                        None,
                        None,
                        100.0,
                        50.0,
                        None,
                        None,
                        5.0,
                    ],
                ]
                return [row for row in rows if row[0] <= params["end"]]
            return []

    def spy_reverse(client, path, start_ms, end_ms, **options):
        captured_fstats_starts.append(start_ms)
        return fetch_funding_stats_reverse(client, path, start_ms, end_ms, **options)

    monkeypatch.setattr("bfx_lakehouse.cli.BitfinexClient", SnapClient)
    monkeypatch.setattr("bfx_lakehouse.cli.fetch_funding_stats_reverse", spy_reverse)
    write_vortex_compact(tbl_25, staging / "data/ohlcv_1m/tBTCUSD/2025.vortex")
    main(
        [
            "incremental-sync",
            "--sync-state",
            str(sync_state),
            "--prev-manifest",
            str(prev_path),
            "--staging-dir",
            str(staging),
            "--force",
            "--skip-download",
            "--dry-run",
        ]
    )
    expected_overlap = ((h_prev - 3_600_000) // 60_000) * 60_000
    assert all(s <= expected_overlap - 60_000 for s in captured_fstats_starts)


def test_build_lakehouse_rejects_incomplete_manifest_and_worker_skips_remote_leases(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest

    from bfx_lakehouse.chunks import ChunkSpec
    from bfx_lakehouse.cli import _run_worker_loop
    from bfx_lakehouse.http_client import RotateIPSignal

    # 1. Worker respects external/remote leased IDs and stops on RotateIPSignal cleanly
    c1 = ChunkSpec("c1", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 0, 120_000, 3)
    c2 = ChunkSpec("c2", "ohlcv:tETHUSD", "candles", "candles", "tETHUSD", "", 0, 120_000, 3)

    class RotatingClient:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def is_bucket_blocked(self, _: str) -> bool:
            return False

        def mark_bucket_blocked(self, _: str) -> None:
            pass

        def get_json(self, *_a, **_kw):
            raise RotateIPSignal("candles", "ip banned")

    monkeypatch.setattr("bfx_lakehouse.cli.BitfinexClient", RotatingClient)
    res = _run_worker_loop(
        [c1, c2],
        tmp_path / "w",
        extra_leased_fn=lambda: {"c1"},  # c1 is owned remotely!
    )
    assert res["outcome"] == "rotate_ip"
    assert res["completed"] == []

    # 2. build-lakehouse with --tasks-manifest raises when any expected chunk is missing
    tasks_path = tmp_path / "tasks.json"
    tasks_path.write_text(
        json.dumps({"end_ms": 120_000, "chunks": [c1.to_dict()]}), encoding="utf-8"
    )
    disc_path = tmp_path / "disc.json"
    disc_path.write_text("{}", encoding="utf-8")
    fut_path = tmp_path / "fut.json"
    fut_path.write_text("[]", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing incomplete chunks"):
        main(
            [
                "build-lakehouse",
                "--raw-dir",
                str(tmp_path / "empty_raw"),
                "--tasks-manifest",
                str(tasks_path),
                "--discovery-json",
                str(disc_path),
                "--futures-json",
                str(fut_path),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )


def test_incremental_sync_daily_cadence_anomalies_and_multiyear_seed(
    tmp_path: Path, monkeypatch
) -> None:
    import pyarrow as pa

    from bfx_lakehouse.manifest import build_dataset_manifest
    from bfx_lakehouse.vortex_io import write_vortex_compact

    staging = tmp_path / "staging"
    # 2021 has non-null close=50.0; 2022..2025 has only NULLs -> multiyear lookback finds 50.0!
    t21 = START_2021_MS
    t26 = 1767225600000 + 5 * 3_600_000  # 2026-01-01 05:00:00Z
    last_sync = t26
    # The previous run was late. The next scheduled day should still sync after 21 hours.
    next_day = last_sync + 21 * 3_600_000

    def make_tbl(ts: int, close_val: float | None, status: int) -> pa.Table:
        return pa.table(
            {
                "ts_utc": pa.array([ts], type=pa.timestamp("ms", tz="UTC")),
                "open": pa.array([close_val], type=pa.float64()),
                "high": pa.array([close_val], type=pa.float64()),
                "low": pa.array([close_val], type=pa.float64()),
                "close": pa.array([close_val], type=pa.float64()),
                "volume": pa.array([1.0 if close_val else None], type=pa.float64()),
                "bar_status": pa.array([status], type=pa.int8()),
                "is_filled": pa.array([False], type=pa.bool_()),
            }
        )

    base = staging / "data/ohlcv_1m/tBTCUSD"
    write_vortex_compact(make_tbl(t21, 50.0, 0), base / "2021.vortex")
    write_vortex_compact(make_tbl(t26, None, 2), base / "2026.vortex")
    prev_manifest = build_dataset_manifest(staging, target_end_ms=t26, version_label="v1")
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(prev_manifest), encoding="utf-8")
    sync_state = tmp_path / "state.json"
    sync_state.write_text(json.dumps({"last_successful_sync_ms": last_sync}), encoding="utf-8")

    class JitterClient:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def get_json(self, bucket: str, path: str, params: dict | None = None):
            p = dict(params or {})
            s = int(p.get("start", 0))
            e = int(p.get("end", next_day + 1))
            if path.endswith("pub:list:pair:futures"):
                return [["BTCF0:USTF0"]]
            if "/v2/candles/trade:1m:tETHUSD/" in path:
                # Keep the exchange alive at 04:00Z and 04:01Z while tBTCUSD is quiet.
                rows = [
                    [t26 - 3_600_000, 3000.0, 3000.0, 3000.0, 3000.0, 1.0],
                    [t26 - 3_540_000, 3000.0, 3000.0, 3000.0, 3000.0, 1.0],
                ]
                return [r for r in rows if s <= r[0] <= e]
            if "/v2/candles/trade:1m:tBTCUSD/" in path:
                # Seed 50.0 from 2021 across quiet 2026 gap, plus clamped high anomaly
                rows = [[next_day, 50.0, 55.0, 49.0, 48.0, 1.0]]
                return [r for r in rows if s <= r[0] <= e]
            if "/v2/liquidations/hist" in path:
                rows = [
                    [
                        [
                            "pos",
                            1,
                            next_day - 1000,
                            None,
                            "tBTCF0:USTF0",
                            1.0,
                            1.0,
                            None,
                            1,
                            1,
                            None,
                            1.0,
                        ]
                    ]
                ]
                return [r for r in rows if s <= r[0][2] <= e]
            return []

    monkeypatch.setattr("bfx_lakehouse.cli.BitfinexClient", JitterClient)
    args = [
        "incremental-sync",
        "--sync-state", str(sync_state),
        "--prev-manifest", str(prev_path),
        "--staging-dir", str(staging),
        "--skip-download", "--dry-run",
    ]
    monkeypatch.setattr(
        "bfx_lakehouse.cli.floor_completed_minute_ms", lambda *_: last_sync + 18 * 3_600_000,
    )
    main(args)
    assert not (staging / "manifest.json").exists()

    monkeypatch.setattr("bfx_lakehouse.cli.floor_completed_minute_ms", lambda *_: next_day)
    main(args)
    out_manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    assert out_manifest["target_end_ms"] == next_day
    assert out_manifest["anomalies"]["ohlc_clamped"] >= 1
    liquidations = read_vortex_table(staging / "data" / "liquidations" / "2026.vortex")
    futures = [row for row in liquidations.to_pylist() if row["is_futures"]]
    assert [row["symbol"] for row in futures] == ["tBTCF0:USTF0"]
    # The multi-year lookback seeds 50.0 into the 04:00Z filled bar.
    btc_26 = read_vortex_table(base / "2026.vortex").to_pydict()
    assert btc_26["close"][1] == 50.0 and btc_26["bar_status"][1] == 1


def test_saturated_liquidation_ms_blocks_completeness_unless_explicitly_allowed(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest

    from bfx_lakehouse.checkpoint import write_raw_chunk_parquet
    from bfx_lakehouse.chunks import ChunkSpec

    t0 = START_2021_MS
    raw_dir = tmp_path / "raw"
    chunk = ChunkSpec(
        "liq_overflow",
        "liquidations:global",
        "liquidations",
        "liquidations",
        "global",
        "",
        t0,
        t0 + 60_000,
        0,
    )
    row = ["pos", 9, t0 + 500, None, "tBTCUSD", 1.0, 30000.0, None, 1, 1, None, None]
    write_raw_chunk_parquet(
        chunk,
        [row],
        raw_dir,
        ms_overflow_warnings=1,
        overflow_timestamps_ms=[t0 + 500],
    )
    disc_path = tmp_path / "disc.json"
    disc_path.write_text("{}", encoding="utf-8")
    fut_path = tmp_path / "fut.json"
    fut_path.write_text("[]", encoding="utf-8")

    # By default, build-lakehouse MUST refuse claiming complete when overflow_timestamps_ms > 0
    with pytest.raises(RuntimeError, match="overflow"):
        main(
            [
                "build-lakehouse",
                "--raw-dir",
                str(raw_dir),
                "--discovery-json",
                str(disc_path),
                "--futures-json",
                str(fut_path),
                "--out-dir",
                str(tmp_path / "out_blocked"),
                "--end-utc",
                str(t0),
            ]
        )

    # With explicit --allow-unresolved-overflow, records unresolved interval in manifest
    out_ok = tmp_path / "out_allowed"
    main(
        [
            "build-lakehouse",
            "--raw-dir",
            str(raw_dir),
            "--discovery-json",
            str(disc_path),
            "--futures-json",
            str(fut_path),
            "--out-dir",
            str(out_ok),
            "--end-utc",
            str(t0),
            "--allow-unresolved-overflow",
        ]
    )
    m = json.loads((out_ok / "manifest.json").read_text(encoding="utf-8"))
    assert m["completeness_verified"] is False
    assert m["unresolved_overflow_timestamps_ms"] == [t0 + 500]


def test_orchestrator_scopes_expected_ids_keeps_failed_kaggle_slot_and_resumes_partial_chunk(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from bfx_lakehouse.chunks import ChunkSpec
    from bfx_lakehouse.cli import _run_worker_loop
    from bfx_lakehouse.http_client import BucketRateLimitedError

    # 1. Orchestrator must NOT treat stale assets from old runs as completing requested chunks,
    #    and failed Kaggle harvest MUST retain the slot instead of overwriting it with a new push.
    chunks = [
        ChunkSpec("req_1", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 0, 120_000, 3)
    ]
    manifest_file = tmp_path / "tasks.json"
    manifest_file.write_text(
        json.dumps({"end_ms": 120_000, "chunk_count": 1, "chunks": [chunks[0].to_dict()]}),
        encoding="utf-8",
    )
    pushed_slots: list[tuple[int, list[str]]] = []
    downloaded_refs: list[tuple[str, int | None]] = []

    monkeypatch.setattr("bfx_lakehouse.cli.ensure_checkpoint_release", lambda *_: None)
    monkeypatch.setattr("bfx_lakehouse.cli.upload_checkpoint_files", lambda *_a, **_kw: None)
    monkeypatch.setattr("bfx_lakehouse.cli.download_release_asset_matches", lambda *_a, **_kw: None)
    # Unrelated chunk "old_99" is complete in release, NOT "req_1"!
    monkeypatch.setattr(
        "bfx_lakehouse.cli.CheckpointPoller",
        lambda *_a, **_kw: SimpleNamespace(
            poll=lambda: {"old_99.meta.json", "old_99.parquet"},
            verified_completed=lambda *_, **__: set(),
        ),
    )
    monkeypatch.setattr("bfx_lakehouse.cli._list_gh_worker_runs", lambda *_: [])
    monkeypatch.setattr("bfx_lakehouse.cli._dispatch_gh_worker", lambda *_a, **_kw: None)
    # Keep local runner idle so Kaggle path runs deterministically
    monkeypatch.setattr(
        "bfx_lakehouse.cli._run_worker_loop",
        lambda *_a, **_kw: {"outcome": "done", "completed": []},
    )

    k_statuses = iter(["complete", "complete"])
    monkeypatch.setattr(
        "bfx_lakehouse.cli.get_kernel_status", lambda *_: next(k_statuses, "running")
    )

    def fake_push(bundle_dir: Path, timeout_seconds: int = 1800):
        slot = int(bundle_dir.name.split("_")[-1])
        meta_txt = (bundle_dir / "worker.py").read_text(encoding="utf-8")
        assert "req_1" in meta_txt
        pushed_slots.append((slot, ["req_1"]))
        return 77

    monkeypatch.setattr("bfx_lakehouse.cli.push_kernel_versioned", fake_push)

    def failing_harvest(kref: str, dest: Path, version: int | None = None):
        downloaded_refs.append((kref, version))
        raise RuntimeError("transient kaggle output error")

    monkeypatch.setattr("bfx_lakehouse.cli.download_kernel_output", failing_harvest)

    work_dir = tmp_path / "work"
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(
        "bfx_lakehouse.cli.time",
        SimpleNamespace(monotonic=lambda: elapsed, time=lambda: elapsed, sleep=advance),
    )

    main(
        [
            "orchestrate-backfill",
            "--repo",
            "wip-bunker-42/repo",
            "--manifest",
            str(manifest_file),
            "--work-dir",
            str(work_dir),
            "--max-gh-workers",
            "0",
            "--kaggle-slots",
            "1",
            "--enable-kaggle",
            "--max-runtime-minutes",
            "0.02",
            "--poll-seconds",
            "1",
        ]
    )
    bstatus = json.loads((work_dir / "backfill_status.json").read_text(encoding="utf-8"))
    assert bstatus["complete"] is False and bstatus["completed_chunks"] == 0
    # Must push to slot 1 ONCE; after harvest failure must NOT overwrite slot 1 with a second push!
    assert len(pushed_slots) == 1
    assert downloaded_refs and downloaded_refs[0][1] == 77
    slots_saved = json.loads((work_dir / "kaggle_slots_state.json").read_text(encoding="utf-8"))
    assert "1" in slots_saved and slots_saved["1"]["version"] == 77

    # A mid-chunk rate limit writes partial state so a retry can start at the saved cursor.
    calls_seen: list[int] = []

    class ResumingClient:
        def __init__(self, *_, **__):
            self.blocked = set()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def is_bucket_blocked(self, _b: str) -> bool:
            return _b in self.blocked

        def mark_bucket_blocked(self, _b: str) -> None:
            self.blocked.add(_b)

        def get_json(self, _b: str, _p: str, params: dict | None = None):
            s = int((params or {})["start"])
            calls_seen.append(s)
            if s == 0:
                return [[0, 1.0, 2.0, 3.0, 0.5, 1.0]]
            if s == 1 and len(calls_seen) == 2:
                raise BucketRateLimitedError("candles", 429, "limit")
            if s == 1:
                return [[60_000, 2.0, 3.0, 4.0, 1.0, 2.0]]
            return []

    monkeypatch.setattr("bfx_lakehouse.cli.BitfinexClient", ResumingClient)
    wdir = tmp_path / "worker_resume"
    r1 = _run_worker_loop([chunks[0]], wdir)
    assert r1["completed"] == []
    assert (wdir / "req_1.part.meta.json").exists()

    # Worker 2 resumes from cursor=1, never re-requests start=0!
    r2 = _run_worker_loop([chunks[0]], wdir)
    assert r2["completed"] == ["req_1"]
    assert 0 not in calls_seen[2:]
    assert not (wdir / "req_1.part.meta.json").exists()
