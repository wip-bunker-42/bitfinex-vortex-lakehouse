from pathlib import Path

import pyarrow as pa
import pytest

from bfx_lakehouse.cli import _splice_year_tables
from bfx_lakehouse.vortex_io import write_vortex_compact


def _table(times: list[int], **columns) -> pa.Table:
    return pa.table({"ts_utc": pa.array(times, type=pa.timestamp("ms", tz="UTC")), **columns})


@pytest.mark.parametrize("status,value", [(2, None), (0, 99.0)])
def test_new_observations_cannot_hide_loss_or_changes_in_overlap(
    tmp_path: Path, status: int, value: float | None
) -> None:
    old = _table([0, 60_000], close=[10.0, 11.0], bar_status=pa.array([0, 0], type=pa.int8()))
    new = _table(
        [60_000, 120_000, 180_000],
        close=[value, 12.0, 13.0],
        bar_status=pa.array([status, 0, 0], type=pa.int8()),
    )
    path = write_vortex_compact(old, tmp_path / "2021.vortex")
    with pytest.raises(RuntimeError, match="observation"):
        _splice_year_tables(path, new, 60_000)


def test_splice_checks_each_stream_and_allows_an_added_nullable_column(tmp_path: Path) -> None:
    old = _table(
        [0, 60_000],
        pos_long=[10.0, 11.0],
        pos_short=pa.array([None, None], type=pa.float64()),
        long_status=pa.array([0, 0], type=pa.int8()),
        short_status=pa.array([2, 2], type=pa.int8()),
    )
    new = _table(
        [60_000, 120_000],
        pos_long=[11.0, 12.0],
        pos_short=[3.0, 4.0],
        long_status=pa.array([0, 0], type=pa.int8()),
        short_status=pa.array([0, 0], type=pa.int8()),
        added_field=[1, 2],
    )
    path = write_vortex_compact(old, tmp_path / "2021.vortex")
    merged = _splice_year_tables(path, new, 60_000)
    assert merged["added_field"].to_pylist() == [None, 1, 2]
    assert merged["pos_short"].to_pylist() == [None, 3.0, 4.0]


def test_liquidation_splice_checks_full_event_identity(tmp_path: Path) -> None:
    old = _table([60_000, 60_000], pos_id=[1, 1], is_match=[0, 1], amount=[1.0, 2.0])
    replacement = _table(
        [60_000, 120_000, 120_001], pos_id=[1, 2, 3], is_match=[1, 1, 1], amount=[2.0, 3.0, 4.0]
    )
    path = write_vortex_compact(old, tmp_path / "2021.vortex")
    with pytest.raises(RuntimeError, match="liquidation"):
        _splice_year_tables(path, replacement, 60_000)


def test_publication_records_intent_before_upload_and_recovers_after_git_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from bfx_lakehouse import publication

    previous = {"target_end_ms": 1, "files": {"old.vortex": {}}}
    candidate = {"target_end_ms": 2, "version_label": "v2", "files": {"new.vortex": {}}}
    operations = []
    journal = publication.PublicationJournal(tmp_path / "journal", "owner/dataset")
    monkeypatch.setattr(
        publication, "publish_dataset_version", lambda *a, **kw: operations.append("upload")
    )

    def wait(dataset: str, expected_min_version: int):
        assert expected_min_version == 2
        assert len(list(journal.directory.glob("*.json"))) == 2
        assert operations == ["upload"]
        return {"status": "ready", "current_version_number": 2}

    monkeypatch.setattr(publication, "wait_for_dataset_ready", wait)
    monkeypatch.setattr(
        publication,
        "verify_remote_dataset_manifest",
        lambda ref, expected, _: candidate if ref == "owner/dataset/2" else None,
    )
    assert publication.publish_verified(
        journal, tmp_path, previous, candidate, current_version=1
    ) == candidate
    monkeypatch.setattr(publication, "read_remote_dataset_manifest", lambda *_: candidate)
    assert publication.reconcile_publication(journal, previous, current_version=2) == candidate
    with pytest.raises(RuntimeError, match="journal"):
        publication.reconcile_publication(
            journal, {"target_end_ms": 0, "files": {}}, current_version=2
        )


def test_bootstrap_refuses_to_replace_a_published_baseline(tmp_path: Path, monkeypatch) -> None:
    from bfx_lakehouse import publication

    monkeypatch.setattr(
        publication, "publish_dataset_version", lambda *a, **kw: pytest.fail("upload called")
    )
    journal = publication.PublicationJournal(tmp_path / "journal", "owner/dataset")
    with pytest.raises(RuntimeError, match="create-only"):
        publication.publish_verified(
            journal, tmp_path, None, {"target_end_ms": 2}, current_version=1
        )


def test_incremental_checkpoint_recovers_fixed_window_and_page_cursor(
    tmp_path: Path, monkeypatch
) -> None:
    from bfx_lakehouse.chunks import ChunkSpec
    from bfx_lakehouse.sync_checkpoint import SyncCheckpoints

    repo = "owner/project"
    remote = {}
    from bfx_lakehouse import sync_checkpoint

    monkeypatch.setattr(sync_checkpoint, "ensure_named_release", lambda *args: None)

    def download(_repo, tag, dest, pattern):
        from fnmatch import fnmatch

        dest.mkdir(parents=True, exist_ok=True)
        for (remote_tag, name), content in remote.items():
            if tag == remote_tag and fnmatch(name, pattern):
                (dest / name).write_bytes(content)

    def upload(_repo, tag, files):
        for file in files:
            remote[tag, file.name] = file.read_bytes()

    monkeypatch.setattr(sync_checkpoint, "download_release_asset_matches", download)
    monkeypatch.setattr(sync_checkpoint, "download_public_release_matches", download)
    monkeypatch.setattr(sync_checkpoint, "upload_checkpoint_files", upload)
    journal = SyncCheckpoints(tmp_path / "first", {"target_end_ms": 1}, repo)
    assert journal.freeze_end(300_000) == 300_000
    chunk = ChunkSpec("range", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 0, 300_000, 3)
    journal.save(chunk, [[60_000, 1.0]], 60_001, [])

    resumed = SyncCheckpoints(tmp_path / "next-runner", {"target_end_ms": 1}, repo)
    assert resumed.freeze_end(600_000) == 300_000
    assert resumed.load(chunk) == ([[60_000, 1.0]], 60_001, [], False)


def test_candles_without_target_feed_evidence_are_missing_source() -> None:
    from bfx_lakehouse.cleaner import clean_candles_1m

    result = clean_candles_1m(
        [], 0, 60_000, {0, 60_000}, [(0, 120_000)], seed_prev_close=10.0,
    )
    assert result.table["bar_status"].to_pylist() == [2, 2]

    rows = [[0, 10.0, 10.0, 10.0, 10.0, 1.0], [60_000, None]]
    result = clean_candles_1m(rows, 0, 60_000, {0, 60_000}, [(0, 120_000)])
    assert result.table["bar_status"].to_pylist() == [0, 2]


def test_kaggle_download_unpacks_data_archive_for_exact_version(tmp_path, monkeypatch) -> None:
    from io import BytesIO
    from zipfile import ZipFile

    from bfx_lakehouse import kaggle_ops

    def fake_download(ref, target, *, filename=None):
        assert ref == "owner/dataset/7" and filename is None
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("funding_stats_1h/fUSD/2021.vortex", b"partition")
        with ZipFile(target, "w") as archive:
            archive.writestr("data.zip", data.getvalue())
        return target

    monkeypatch.setattr(kaggle_ops, "_download_public_dataset", fake_download, raising=False)
    kaggle_ops.download_dataset_files("owner/dataset/7", tmp_path)
    file = tmp_path / "data/funding_stats_1h/fUSD/2021.vortex"
    assert file.read_bytes() == b"partition"


def test_checkpoint_poller_refreshes_next_page_even_if_first_is_unchanged(monkeypatch) -> None:
    import json
    from types import SimpleNamespace

    from bfx_lakehouse.checkpoint import CheckpointPoller

    def api(cmd, **_):
        if "releases/tags/" in cmd[2]:
            return SimpleNamespace(returncode=0, stdout="42", stderr="")
        if "page=100&page=1" in cmd[3]:
            if "-H" in cmd:
                return SimpleNamespace(returncode=1, stdout="HTTP/2 304\n\n", stderr="")
            names = [{"name": f"checkpoint-{i}.parquet"} for i in range(100)]
        elif "-H" in cmd:
            names = [{"name": "new.meta.json"}, {"name": "new.parquet"}]
        else:
            names = []
        return SimpleNamespace(
            returncode=0, stdout=f'HTTP/2 200\netag: "page"\n\n{json.dumps(names)}', stderr=""
        )

    monkeypatch.setattr("bfx_lakehouse.checkpoint.subprocess.run", api)
    poller = CheckpointPoller("owner/project", target_chunk_ids={"chunk"})
    assert "new.meta.json" not in poller.poll()
    assert {"new.meta.json", "new.parquet"} <= poller.poll()
