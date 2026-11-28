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
    assert "create" in create_cmd and "-u" in create_cmd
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
    monkeypatch.setattr(mod, "_fetch_chunk", lambda *_: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        mod.main()
    err_summary = json.loads((tmp_path / "worker_summary.json").read_text(encoding="utf-8"))
    assert err_summary["outcome"] == "error"


