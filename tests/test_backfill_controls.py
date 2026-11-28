import json
import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

from bfx_lakehouse.catalog import START_2021_MS
from bfx_lakehouse.chunks import make_chunk_id
from bfx_lakehouse.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_dispatch_accepts_canonical_funding_metric_chunk_ids() -> None:
    workflow = (ROOT / ".github/workflows/backfill-worker.yml").read_text(encoding="utf-8")
    match = re.search(r'"\$CHUNK_IDS" =~ (\S+)', workflow)
    assert match is not None
    pattern = match.group(1)
    good = [
        make_chunk_id(f"fmetric:fUSD:{metric}", 0, 60_000)
        for metric in ("funding.size", "credits.size")
    ]
    assert re.fullmatch(pattern, ",".join(good))
    assert re.fullmatch(pattern, "../outside") is None


def test_vortex_requirement_uses_the_tested_compact_writer() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirement = next(
        value for value in config["project"]["dependencies"] if value.startswith("vortex-data")
    )
    import vortex as vx

    assert requirement == f"vortex-data=={version('vortex-data')}"
    assert callable(vx.io.VortexWriteOptions.compact)


def test_builder_rejects_explicit_cutoff_conflicting_with_tasks_manifest(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks.json"
    tasks.write_text(
        json.dumps({"start_ms": START_2021_MS, "end_ms": START_2021_MS + 180_000, "chunks": []}),
        encoding="utf-8",
    )
    seed = tmp_path / "source.json"
    seed.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="cutoff.*tasks manifest"):
        main([
            "build-lakehouse",
            "--tasks-manifest", str(tasks),
            "--raw-dir", str(tmp_path / "raw"),
            "--discovery-json", str(seed),
            "--futures-json", str(seed),
            "--out-dir", str(tmp_path / "out"),
            "--end-utc", str(START_2021_MS),
        ])


def test_prepare_rejects_a_frozen_plan_for_different_bounds(tmp_path: Path, monkeypatch) -> None:
    from bfx_lakehouse import cli

    plan = tmp_path / "tasks_manifest.json"
    plan.write_text(
        json.dumps({"start_ms": START_2021_MS, "end_ms": START_2021_MS + 180_000, "chunks": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "ensure_named_release", lambda *_: None)
    monkeypatch.setattr(cli, "download_release_asset_matches", lambda *_, **_kw: None)
    with pytest.raises(ValueError, match="frozen backfill scope"):
        main([
            "prepare-backfill",
            "--repo", "owner/repo",
            "--work-dir", str(tmp_path),
            "--start-utc", str(START_2021_MS),
            "--end-utc", str(START_2021_MS + 120_000),
        ])


def test_backfill_lease_persist_waits_out_kaggle_throttle(monkeypatch) -> None:
    from bfx_lakehouse import cli
    from bfx_lakehouse.kaggle_ops import KaggleCommandError

    calls = []
    waits = []
    limited = KaggleCommandError(1, ["kaggle"], stderr="429 Client Error: Too Many Requests")

    def persist():
        calls.append(True)
        if len(calls) == 1:
            raise limited

    monkeypatch.setattr(cli.time, "monotonic", lambda: 100 + sum(waits))
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    assert cli._persist_backfill_state(persist, deadline=500)
    assert len(calls) == 2 and waits == [60]


def test_github_lease_survives_long_queue_and_recovers_run_id(monkeypatch) -> None:
    from bfx_lakehouse import cli

    jobs = {"saved": {"chunks": ["c1"], "run_id": None, "reserved_at": 1.0}}
    runs = [{"databaseId": 42, "displayTitle": "Backfill saved", "status": "queued"}]
    cli._reconcile_github_leases("owner/repo", jobs, runs, now=4_000)
    assert jobs["saved"]["run_id"] == 42

    monkeypatch.setattr(cli, "_get_gh_worker_status", lambda repo, run: "in_progress")
    cli._reconcile_github_leases("owner/repo", jobs, [], now=8_000)
    assert "saved" in jobs

    runs[0]["status"] = "completed"
    cli._reconcile_github_leases("owner/repo", jobs, runs, now=12_000)
    assert jobs == {}


def test_kaggle_ambiguous_dispatch_only_releases_after_confirmed_absence(monkeypatch) -> None:
    from bfx_lakehouse import cli
    from bfx_lakehouse.kaggle_ops import KernelRun

    assignment = {"chunks": ["c1"], "version": None, "attempt_id": "attempt",
                  "reserved_at": 100.0}
    monkeypatch.setattr(cli, "get_latest_kernel_run", lambda _: None)
    assert cli._poll_kaggle_lease("owner/worker", assignment, now=101)[0] == "wait"
    assert cli._poll_kaggle_lease("owner/worker", assignment, now=500)[0] == "release"

    monkeypatch.setattr(
        cli, "get_latest_kernel_run",
        lambda _: KernelRun(7, "queued", "ATTEMPT_ID = 'attempt'\n"),
    )
    assert cli._poll_kaggle_lease("owner/worker", assignment, now=500)[0] == "wait"
    assert assignment["version"] == 7
    monkeypatch.setattr(
        cli, "get_kernel_status", lambda ref: "complete" if ref.endswith("/7") else "",
    )
    assert cli._poll_kaggle_lease("owner/worker", assignment, now=501)[0] == "harvest"


def test_adjacent_liquidations_preserve_chunk_boundaries_with_fewer_requests(
    tmp_path, monkeypatch,
):
    from bfx_lakehouse import cli
    from bfx_lakehouse.checkpoint import read_raw_chunk_parquet
    from bfx_lakehouse.chunks import ChunkSpec

    calls = []
    events = [
        ["pos", ts, ts, None, "tBTCF0:USTF0", 1.0, 2.0, None, 1, 1, None, 1.0]
        for ts in [1, 9, 10, 15, 20, 29, 30]
    ]

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def is_bucket_blocked(self, _):
            return False

        def get_json(self, _bucket, _path, params):
            calls.append(params)
            return [event for event in events if params["start"] <= event[2] <= params["end"]]

    monkeypatch.setattr(cli, "BitfinexClient", Client)
    chunks = [
        ChunkSpec(f"c{i}", "liquidations:global", "liquidations", "liquidations",
                  "global", "", start, start + 10, 0)
        for i, start in enumerate((0, 10, 20))
    ]
    slow, fast = tmp_path / "separate", tmp_path / "combined"
    cli._run_worker_loop(chunks, slow)
    separate_calls = len(calls)
    calls.clear()
    result = cli._run_worker_loop(chunks, fast, coalesce_liquidations=True)
    assert result["completed"] == ["c0", "c1", "c2"]
    assert (separate_calls, len(calls)) == (7, 2)
    for chunk in chunks:
        name = f"{chunk.chunk_id}.parquet"
        observed = read_raw_chunk_parquet(fast / name)
        assert observed == read_raw_chunk_parquet(slow / name)
        assert all(chunk.start_ms <= event[2] < chunk.end_ms for event in observed)


def test_interrupted_combined_liquidations_keep_finished_chunks_and_resume(tmp_path, monkeypatch):
    from bfx_lakehouse import cli
    from bfx_lakehouse.checkpoint import read_partial_chunk_state
    from bfx_lakehouse.chunks import ChunkSpec
    from bfx_lakehouse.pagination import WorkerDeadlineReached

    chunks = [
        ChunkSpec(f"chunk-{i}", "liquidations:global", "liquidations", "liquidations",
                  "global", "", start, start + 10, 0)
        for i, start in enumerate((0, 10, 20))
    ]
    row = ["pos", 12, 12, None, "tBTCF0:USTF0", 1.0, 2.0, None, 1, 1, None, 1.0]

    def abort(_client, _start, _end, **kwargs):
        kwargs["on_page"]([row], 15, [])
        raise WorkerDeadlineReached("simulated deadline")

    monkeypatch.setattr(cli, "fetch_liquidations_forward", abort)
    completed = []
    with pytest.raises(WorkerDeadlineReached):
        cli._fetch_adjacent_liquidation_chunks(None, chunks, tmp_path, 1, completed)
    assert completed == ["chunk-0"]
    assert (tmp_path / "chunk-0.meta.json").is_file()
    assert read_partial_chunk_state("chunk-1", tmp_path) == ([row], 15, [])
    assert not (tmp_path / "chunk-2.meta.json").exists()
