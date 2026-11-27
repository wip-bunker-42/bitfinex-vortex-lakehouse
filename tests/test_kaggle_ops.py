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
