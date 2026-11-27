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
