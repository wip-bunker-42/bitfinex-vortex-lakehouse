import json
from pathlib import Path

from bfx_lakehouse.chunks import ChunkSpec
from bfx_lakehouse.kaggle_ops import (
    build_kaggle_kernel_bundle,
    publish_dataset_version,
    write_dataset_metadata,
)


def test_dataset_metadata_has_cc_by_nc_nd_and_zip_dir_mode_no_delete(
    tmp_path: Path, monkeypatch
) -> None:
    meta_path = write_dataset_metadata(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["licenses"] == [{"name": "CC-BY-NC-ND-4.0"}]
    assert meta["id"].startswith("aqwefijkl/")
    assert meta["isPrivate"] is False

    recorded_cmds: list[list[str]] = []
    monkeypatch.setattr("bfx_lakehouse.kaggle_ops._run_cmd", lambda cmd: recorded_cmds.append(cmd))
    publish_dataset_version(tmp_path, message="init", create_if_missing=True)
    publish_dataset_version(tmp_path, message="sync 2026-11-27", create_if_missing=False)
    create_cmd, ver_cmd = recorded_cmds[0], recorded_cmds[1]
    assert "create" in create_cmd and "--public" in create_cmd
    assert "-r" in create_cmd and "zip" in create_cmd
    assert "version" in ver_cmd and "-t" in ver_cmd and "-r" in ver_cmd and "zip" in ver_cmd
    assert "-d" not in ver_cmd and "--delete-old-versions" not in ver_cmd


def test_kaggle_worker_bundle_has_internet_enabled_and_valid_python(tmp_path: Path) -> None:
    chunks = [
        ChunkSpec(
            "c1",
            "ohlcv:tBTCUSD",
            "candles",
            "candles",
            "tBTCUSD",
            "",
            1609459200000,
            1609545600000,
            3,
        )
    ]
    bundle = build_kaggle_kernel_bundle(slot_index=1, chunks=chunks, out_dir=tmp_path)
    kmeta = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert kmeta["enable_internet"] is True
    assert kmeta["enable_gpu"] is False
    assert kmeta["id"] == "aqwefijkl/bfx-vortex-worker-1"
    assert kmeta["id"].split("/")[1] == kmeta["title"].lower().replace(" ", "-")
    script_src = (bundle / "worker.py").read_text(encoding="utf-8")
    compile(script_src, "worker.py", "exec")
    assert "GITHUB" not in script_src and "GH_TOKEN" not in script_src
    assert "ohlcv:tBTCUSD" in script_src and "__CHUNKS_JSON__" not in script_src


def test_kaggle_worker_does_not_false_trigger_429_on_11010_timestamp(tmp_path: Path) -> None:
    import importlib.util

    chunks = [
        ChunkSpec(
            "c_11010",
            "ohlcv:tBTCUSD",
            "candles",
            "candles",
            "tBTCUSD",
            "",
            1611010000000,
            1611010120000,
            3,
        )
    ]
    bundle = build_kaggle_kernel_bundle(slot_index=2, chunks=chunks, out_dir=tmp_path)
    spec = importlib.util.spec_from_file_location("kworker_test", bundle / "worker.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    calls = 0

    def fake_http_get(_url: str) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, json.dumps([[1611010020000, 35000.0, 35010.0, 35020.0, 34990.0, 1.0]])
        return 200, "[]"

    sess = mod.PacedSession()
    sess._http_get = fake_http_get
    rows, _ = mod._fetch_chunk(sess, chunks[0].to_dict())
    assert len(rows) == 1
    assert rows[0][0] == 1611010020000


def test_kaggle_worker_respects_soft_time_limit_and_writes_summary_in_finally(
    tmp_path: Path, monkeypatch
) -> None:
    import importlib.util
    from types import SimpleNamespace

    import pytest

    chunks = [
        ChunkSpec("c1", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 0, 120_000, 3),
        ChunkSpec("c2", "ohlcv:tETHUSD", "candles", "candles", "tETHUSD", "", 0, 120_000, 3),
    ]
    bundle = build_kaggle_kernel_bundle(slot_index=3, chunks=chunks, out_dir=tmp_path)
    spec = importlib.util.spec_from_file_location("kworker_time", bundle / "worker.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "MAX_RUNTIME_SECONDS", 1.0)
    ticks = iter([0.0, 2.0, 2.0])
    monkeypatch.setattr(
        mod, "time", SimpleNamespace(monotonic=lambda: next(ticks, 2.0), sleep=lambda _: None)
    )
    mod.main()
    summary = json.loads((tmp_path / "worker_summary.json").read_text(encoding="utf-8"))
    assert summary["outcome"] == "time_limit"
    assert summary["remaining"] == 2

    # Also verify finally: writes worker_summary.json with outcome="error" on crash
    monkeypatch.setattr(mod, "MAX_RUNTIME_SECONDS", 1500.0)
    monkeypatch.setattr(
        mod, "_fetch_chunk", lambda *_, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        mod.main()
    err_summary = json.loads((tmp_path / "worker_summary.json").read_text(encoding="utf-8"))
    assert err_summary["outcome"] == "error"


def test_default_dataset_title_and_metadata_validation(tmp_path: Path) -> None:
    import pytest

    from bfx_lakehouse.kaggle_ops import (
        DEFAULT_DATASET_SLUG,
        DEFAULT_DATASET_TITLE,
        load_worker_template,
    )

    assert 6 <= len(DEFAULT_DATASET_TITLE) <= 50
    assert 6 <= len(DEFAULT_DATASET_SLUG) <= 50
    with pytest.raises(ValueError, match="50"):
        write_dataset_metadata(tmp_path, title="x" * 51)
    with pytest.raises(ValueError, match="50"):
        write_dataset_metadata(tmp_path, slug="s" * 51)
    src = load_worker_template()
    assert "__CHUNKS_JSON__" in src


def test_wait_for_dataset_ready_versioned_kernel_output_and_manifest_check(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest

    from bfx_lakehouse.kaggle_ops import (
        download_kernel_output,
        get_dataset_status_info,
        push_kernel_versioned,
        verify_remote_dataset_manifest,
        wait_for_dataset_ready,
    )

    # 1. Parse version returned by push_kernel
    monkeypatch.setattr(
        "bfx_lakehouse.kaggle_ops._run_cmd",
        lambda _cmd: "Kernel version 14 successfully pushed.  Please check progress at https://...",
    )
    assert push_kernel_versioned(tmp_path) == 14

    # 2. Versioned kernel output targets owner/slug/version
    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str]) -> str:
        seen_cmds.append(cmd)
        return ""

    monkeypatch.setattr("bfx_lakehouse.kaggle_ops._run_cmd", fake_run)
    download_kernel_output("aqwefijkl/bfx-vortex-worker-1", tmp_path / "kout", version=14)
    assert "aqwefijkl/bfx-vortex-worker-1/14" in seen_cmds[-1]

    # 3. Poll dataset status JSON until pending -> ready & version >= expected
    statuses = iter(
        [
            json.dumps({"status": "pending", "current_version_number": 2}),
            json.dumps({"status": "ready", "current_version_number": 3}),
        ]
    )
    monkeypatch.setattr("bfx_lakehouse.kaggle_ops._run_cmd", lambda _c: next(statuses))
    info = wait_for_dataset_ready(
        "aqwefijkl/bitfinex-spot-margin-funding-vortex",
        expected_min_version=3,
        sleeper=lambda _: None,
    )
    assert info["status"] == "ready" and info["current_version_number"] == 3

    monkeypatch.setattr(
        "bfx_lakehouse.kaggle_ops._run_cmd",
        lambda _c: json.dumps({"status": "error", "current_version_number": 2}),
    )
    with pytest.raises(RuntimeError, match="error"):
        wait_for_dataset_ready(
            "aqwefijkl/bitfinex-spot-margin-funding-vortex", sleeper=lambda _: None
        )

    assert get_dataset_status_info.__name__ == "get_dataset_status_info"

    # 4. Remote manifest verification detects stale/mismatched Kaggle file
    def fake_dl(ref: str, filename: str, dest_dir: Path) -> Path:
        p = dest_dir / filename
        p.write_text(json.dumps({"version_label": "old", "files": {}}), encoding="utf-8")
        return p

    monkeypatch.setattr("bfx_lakehouse.kaggle_ops.download_dataset_file", fake_dl)
    with pytest.raises(RuntimeError, match="Remote manifest mismatch"):
        verify_remote_dataset_manifest(
            "aqwefijkl/bitfinex-spot-margin-funding-vortex",
            expected_manifest={
                "version_label": "sync-2026-11-28", "target_end_ms": 100, "files": {},
            },
            tmp_dir=tmp_path,
        )


def test_kaggle_worker_rejects_client_errors_and_non_list_json_and_tracks_overflow_ts(
    tmp_path: Path,
) -> None:
    import importlib.util

    import pytest

    chunks = [
        ChunkSpec(
            "c_liq", "liquidations:global", "liquidations", "liquidations", "global", "", 0, 9000, 0
        )
    ]
    bundle = build_kaggle_kernel_bundle(slot_index=4, chunks=chunks, out_dir=tmp_path)
    spec = importlib.util.spec_from_file_location("kworker_batchb", bundle / "worker.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    # HTTP 400 ["error", 10020, ...] must raise client RuntimeError, NOT BucketBlocked!
    sess = mod.PacedSession()
    sess._http_get = lambda _u: (400, json.dumps(["error", 10020, "request parameters error"]))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        sess.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist")
    assert "candles" not in sess.blocked_groups

    # HTTP 200 "{}" must NOT be treated as empty page []!
    sess2 = mod.PacedSession()
    sess2._http_get = lambda _u: (200, "{}")
    with pytest.raises(ValueError, match="Expected list"):
        mod._fetch_chunk(sess2, chunks[0].to_dict())

    # Saturated millisecond overflow timestamps must be tracked in chunk result & meta.json
    pages = iter(
        [
            [
                [["pos", 1, 5000, None, "tBTCUSD", 1.0, 30000.0, None, 0, 0, None, None]],
                [["pos", 2, 5000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, None]],
            ]
            + [
                [["pos", i, 5000, None, "tBTCUSD", 1.0, 30000.0, None, 0, 0, None, None]]
                for i in range(3, 501)
            ],
            [],
        ]
    )
    sess3 = mod.PacedSession()
    sess3.get_json = lambda *_a, **_kw: next(pages)
    rows, overflow_ts = mod._fetch_chunk(sess3, chunks[0].to_dict())
    assert len(rows) == 500 and overflow_ts == [5000]
    mod._write_chunk(chunks[0].to_dict(), rows, overflow_ts, tmp_path)
    meta = json.loads((tmp_path / "c_liq.meta.json").read_text(encoding="utf-8"))
    assert meta["ms_overflow_warnings"] == 1
    assert meta["overflow_timestamps_ms"] == [5000]


def test_kaggle_worker_persists_partial_pages_on_mid_chunk_rate_limit(
    tmp_path: Path, monkeypatch
) -> None:
    import importlib.util

    chunks = [
        ChunkSpec(
            "c_part", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 1000, 100000, 3
        )
    ]
    bundle = build_kaggle_kernel_bundle(slot_index=5, chunks=chunks, out_dir=tmp_path)
    spec = importlib.util.spec_from_file_location("kworker_partial", bundle / "worker.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    monkeypatch.chdir(tmp_path)
    calls = 0

    def fake_http_get(url: str) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, json.dumps([[1000, 1.0, 2.0, 3.0, 0.5, 4.0]])
        return 429, json.dumps(["error", 11010, "ratelimit: error"])

    orig_init = mod.PacedSession.__init__

    def patched_init(self):
        orig_init(self)
        self._http_get = fake_http_get

    monkeypatch.setattr(mod.PacedSession, "__init__", patched_init)
    mod.main()
    # Must NOT discard page 1 when page 2 gets 429; must write .part.meta.json + .part.parquet!
    assert (tmp_path / "c_part.part.meta.json").exists()
    pmeta = json.loads((tmp_path / "c_part.part.meta.json").read_text(encoding="utf-8"))
    assert pmeta["status"] == "PARTIAL"
    assert pmeta["cursor_ms"] == 1001
    assert pmeta["row_count"] == 1
def test_kaggle_status_retries_transient_host_errors(monkeypatch):
    import subprocess

    from bfx_lakehouse import kaggle_ops

    calls = []
    sleeps = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) < 3:
            error = "429 Client Error: Too Many Requests" if len(calls) == 1 else "Connection reset"
            raise subprocess.CalledProcessError(1, cmd, stderr=error)
        return subprocess.CompletedProcess(
            cmd, 0, '{"status":"ready","current_version_number":2}', "",
        )

    monkeypatch.setattr(kaggle_ops.subprocess, "run", run)
    monkeypatch.setattr(kaggle_ops.time, "sleep", sleeps.append)
    assert kaggle_ops.get_dataset_status_info("owner/checkpoint") == {
        "status": "ready", "current_version_number": 2,
    }
    assert len(calls) == 3 and len(sleeps) == 2 and sleeps[0] >= 30


def test_kaggle_version_listing_checks_next_numbered_page_without_token(monkeypatch):
    from types import SimpleNamespace

    from bfx_lakehouse import kaggle_ops

    class Api:
        def dataset_list_with_response(self, *, mine, page, page_size):
            assert mine and page_size == 20
            names = [f"shard-{i}" for i in (range(20) if page == 1 else range(20, 23))]
            return SimpleNamespace(
                datasets=[
                    SimpleNamespace(ref=f"owner/{name}", current_version_number=2)
                    for name in names
                ],
                next_page_token=None,
            )

    monkeypatch.setattr(kaggle_ops, "_authenticated_kaggle_api", Api)
    assert kaggle_ops.list_owned_dataset_versions({"owner/shard-0", "owner/shard-22"}) == {
        "owner/shard-0": 2, "owner/shard-22": 2,
    }


def test_kaggle_write_failure_reports_the_provider_error_without_retry(monkeypatch):
    import subprocess

    import pytest

    from bfx_lakehouse import kaggle_ops

    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd, stderr="503 Server Error: unavailable")

    monkeypatch.setattr(kaggle_ops.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError, match="503 Server Error"):
        kaggle_ops._run_cmd(["kaggle", "datasets", "version", "-p", "staging"])
    assert len(calls) == 1
