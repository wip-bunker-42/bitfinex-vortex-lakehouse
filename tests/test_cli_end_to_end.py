import json
from pathlib import Path

from bfx_lakehouse.catalog import START_2021_MS
from bfx_lakehouse.cli import main
from bfx_lakehouse.vortex_io import read_vortex_table


def test_end_to_end_discover_worker_build_and_dry_sync(tmp_path: Path, monkeypatch) -> None:
    t0 = START_2021_MS
    t1 = t0 + 60_000
    t2 = t0 + 120_000
    t3 = t0 + 180_000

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
    assert liq_2021["symbol"].to_pylist() == ["tBTCUSD"]

    # Incremental sync dry-run into t3 without hitting real Kaggle CLI
    monkeypatch.setattr("bfx_lakehouse.cli.dataset_exists", lambda *_: False)
    monkeypatch.setattr("bfx_lakehouse.cli.floor_completed_minute_ms", lambda *_: t3)
    sync_state = tmp_path / "sync_state.json"
    sync_state.write_text(json.dumps({"last_successful_sync_ms": 0}), encoding="utf-8")
    prev_manifest = tmp_path / "prev_manifest.json"
    prev_manifest.write_text(
        (staging / "manifest.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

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
    assert liq_updated["symbol"].to_pylist() == ["tBTCUSD", "tETHUSD"]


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
    monkeypatch.setattr("bfx_lakehouse.cli.dataset_exists", lambda *_: False)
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
                return [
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
            return []

    def spy_reverse(client, path, start_ms, end_ms, limit=250):
        captured_fstats_starts.append(start_ms)
        return client.get_json("funding_stats", path, {"end": end_ms})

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


def test_incremental_sync_cron_jitter_slack_anomalies_and_multiyear_seed(
    tmp_path: Path, monkeypatch
) -> None:
    import pyarrow as pa

    from bfx_lakehouse.manifest import build_dataset_manifest
    from bfx_lakehouse.vortex_io import write_vortex_compact

    staging = tmp_path / "staging"
    # 2021 has non-null close=50.0; 2022..2025 has only NULLs -> multiyear lookback finds 50.0!
    t21 = START_2021_MS
    t26 = 1767225600000 + 2 * 3_600_000  # 2026-01-01 02:00:00Z
    last_sync = t26
    # 9d 23h 15m later (within 2h cron jitter slack -> SHOULD sync, NOT skip!)
    now_jitter = last_sync + (10 * 86_400_000) - (45 * 60_000)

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
            e = int(p.get("end", now_jitter + 1))
            if path.endswith("pub:list:pair:futures"):
                return [["BTCF0:USTF0"]]
            if "/v2/candles/trade:1m:tETHUSD/" in path:
                # Keep exchange alive at 01:00Z and 01:01Z while tBTCUSD is quiet
                rows = [
                    [t26 - 3_600_000, 3000.0, 3000.0, 3000.0, 3000.0, 1.0],
                    [t26 - 3_540_000, 3000.0, 3000.0, 3000.0, 3000.0, 1.0],
                ]
                return [r for r in rows if s <= r[0] <= e]
            if "/v2/candles/trade:1m:tBTCUSD/" in path:
                # Seed 50.0 from 2021 across quiet 2026 gap, plus clamped high anomaly
                rows = [[now_jitter, 50.0, 55.0, 49.0, 48.0, 1.0]]
                return [r for r in rows if s <= r[0] <= e]
            if "/v2/liquidations/hist" in path:
                rows = [
                    [
                        [
                            "pos",
                            1,
                            now_jitter - 1000,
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
    monkeypatch.setattr("bfx_lakehouse.cli.dataset_exists", lambda *_: False)
    monkeypatch.setattr("bfx_lakehouse.cli.floor_completed_minute_ms", lambda *_: now_jitter)

    main(
        [
            "incremental-sync",
            "--sync-state",
            str(sync_state),
            "--prev-manifest",
            str(prev_path),
            "--staging-dir",
            str(staging),
            "--skip-download",
            "--dry-run",
        ]
    )
    out_manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    # Must NOT have skipped (manifest regenerated for now_jitter) and must track anomalies!
    assert out_manifest["target_end_ms"] == now_jitter
    assert out_manifest["anomalies"]["ohlc_clamped"] >= 1
    assert out_manifest["anomalies"]["futures_filtered"] >= 1
    # Verify multi-year lookback seeded 50.0 into bar_status=1 at t26 - 3_600_000 (01:00Z)!
    btc_26 = read_vortex_table(base / "2026.vortex").to_pydict()
    assert btc_26["close"][1] == 50.0 and btc_26["bar_status"][1] == 1



