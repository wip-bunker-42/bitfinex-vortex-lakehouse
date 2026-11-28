import json

import pytest


@pytest.fixture
def fake_kaggle(monkeypatch):
    from bfx_lakehouse import kaggle_backfill_checkpoints as backfill
    from bfx_lakehouse import kaggle_checkpoint_store as module

    datasets = {}
    downloads = []

    def version(ref, *, allow_create):
        assert allow_create
        return len(datasets.get(ref, [])) or None

    def list_versions(refs):
        return {ref: len(datasets[ref]) for ref in refs if ref in datasets}

    def publish(staging, _message, *, create_if_missing):
        metadata = json.loads((staging / "dataset-metadata.json").read_bytes())
        assert metadata["isPrivate"] is True
        versions = datasets.setdefault(metadata["id"], [])
        assert create_if_missing is (not versions)
        versions.append({path.name: path.read_bytes() for path in staging.iterdir()})

    def wait(ref, *, expected_min_version):
        assert len(datasets[ref]) >= expected_min_version
        return {"status": "ready", "current_version_number": len(datasets[ref])}

    def download(pinned, name, dest):
        ref, version = pinned.rsplit("/", 1)
        downloads.append((int(version), name))
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / name
        target.write_bytes(datasets[ref][int(version) - 1][name])
        return target

    monkeypatch.setattr(module, "current_dataset_version", version)
    monkeypatch.setattr(module, "publish_dataset_version", publish)
    monkeypatch.setattr(module, "wait_for_dataset_ready", wait)
    monkeypatch.setattr(module, "download_checkpoint_file", download)
    monkeypatch.setattr(backfill, "list_owned_dataset_versions", list_versions)
    return module, datasets, downloads


def test_checkpoint_batches_are_private_incremental_and_restorable(tmp_path, fake_kaggle):
    module, datasets, downloads = fake_kaggle
    ref = "owner/checkpoints-job"
    source = tmp_path / "source"
    source.mkdir()
    first, second = source / "first.parquet", source / "second.meta.json"
    first.write_bytes(b"unchanged")
    second.write_bytes(b"old")
    writer = module.KaggleCheckpointStore(ref)
    assert writer.put({first.name: first, second.name: second}) == 1
    second.write_bytes(b"new")
    assert writer.put({first.name: first, second.name: second}) == 2
    assert writer.put({first.name: first}) == 2
    assert len(datasets[ref]) == 2

    reader = module.KaggleCheckpointStore(ref)
    out = tmp_path / "restored"
    assert reader.restore(
        tmp_path / "pinned", "*.json", pinned_version=1,
    ) == {second.name}
    assert (tmp_path / "pinned" / second.name).read_bytes() == b"old"
    downloads.clear()
    assert reader.restore(out, "*.json") == {second.name}
    assert (out / second.name).read_bytes() == b"new"
    assert (1, module.BATCH_NAME) not in downloads
    assert reader.restore(out, "*.parquet") == {first.name}
    assert (out / first.name).read_bytes() == b"unchanged"


def test_checkpoint_restore_rejects_files_with_wrong_checksum(tmp_path, fake_kaggle):
    module, datasets, _ = fake_kaggle
    from io import BytesIO
    from zipfile import ZipFile

    ref = "owner/checkpoints-job"
    source = tmp_path / "first.parquet"
    source.write_bytes(b"expected")
    store = module.KaggleCheckpointStore(ref)
    store.put({source.name: source})
    replacement = BytesIO()
    with ZipFile(replacement, "w") as archive:
        archive.writestr(source.name, b"changed!")
    datasets[ref][0][module.BATCH_NAME] = replacement.getvalue()
    with pytest.raises(ValueError, match="SHA-256"):
        store.restore(tmp_path / "out")
    assert not (tmp_path / "out" / source.name).exists()


def test_checkpoint_batches_reject_paths_outside_store(tmp_path, fake_kaggle):
    module, datasets, _ = fake_kaggle
    source = tmp_path / "sample"
    source.write_bytes(b"sample")
    with pytest.raises(ValueError, match="Unsafe checkpoint path"):
        module.KaggleCheckpointStore("owner/checkpoints-job").put({"../outside": source})
    assert not datasets


def test_checkpoint_upload_retries_an_explicit_throttle(tmp_path, fake_kaggle, monkeypatch):
    import subprocess

    module, datasets, _ = fake_kaggle
    publish = module.publish_dataset_version
    hits = []
    waits = []

    def throttled_once(*args, **kwargs):
        hits.append(True)
        if len(hits) == 1:
            raise subprocess.CalledProcessError(
                1, ["kaggle"], stderr="429 Client Error: Too Many Requests",
            )
        return publish(*args, **kwargs)

    monkeypatch.setattr(module, "publish_dataset_version", throttled_once)
    monkeypatch.setattr(module.time, "sleep", waits.append)
    store = module.KaggleCheckpointStore("owner/checkpoints-job")
    path = tmp_path / "c1.parquet"
    path.write_bytes(b"checkpoint")
    assert store.put({path.name: path}) == 1
    assert len(hits) == 2 and len(waits) == 1 and waits[0] >= 30
    assert len(datasets[store.ref]) == 1


def test_backfill_poll_lists_shards_once_and_downloads_only_new_indexes(
    tmp_path, fake_kaggle, monkeypatch,
):
    from bfx_lakehouse import kaggle_backfill_checkpoints as backfill

    module, _, downloads = fake_kaggle
    ref = "owner/checkpoints-job"
    writer = backfill.worker_checkpoint_store(ref, 1)
    sample = tmp_path / "sample.parquet"
    sample.write_bytes(b"first")
    writer.put({sample.name: sample})
    reader = backfill.KaggleBackfillCheckpoints(ref, github_slots=3)
    calls = []
    versions = {writer.ref: 1}

    def list_versions(refs):
        calls.append(refs)
        return dict(versions)

    def unexpected_status(*_args, **_kwargs):
        pytest.fail("Routine polling made a per-shard status request")

    monkeypatch.setattr(backfill, "list_owned_dataset_versions", list_versions)
    with monkeypatch.context() as patch:
        downloads.clear()
        patch.setattr(module, "current_dataset_version", unexpected_status)
        assert reader.poll() == {sample.name}
        assert reader.poll() == {sample.name}
        versions.clear()  # An eventually consistent listing must keep the verified index.
        assert reader.poll() == {sample.name}
        assert calls == [{store.ref for store in reader.stores}] * 3
        assert downloads == [(1, module.INDEX_NAME)]

    sample.write_bytes(b"second")
    writer.put({sample.name: sample})
    versions[writer.ref] = 2
    assert reader.poll() == {sample.name}
    assert reader.github[1].version == 2


def test_backfill_resumes_and_assembles_from_kaggle(tmp_path, fake_kaggle, monkeypatch):
    from bfx_lakehouse import cli
    from bfx_lakehouse.catalog import START_2021_MS
    from bfx_lakehouse.checkpoint import write_raw_chunk_parquet
    from bfx_lakehouse.discovery import SeriesDiscovery
    from bfx_lakehouse.vortex_io import read_vortex_table

    ref = "owner/checkpoints-job"
    start = START_2021_MS
    end = start + 120_000
    prepared = tmp_path / "prepared"
    staged = tmp_path / "staging"

    def discover(args):
        from pathlib import Path

        directory = Path(args.out_dir)
        directory.mkdir()
        catalog = {
            "liquidations:global": SeriesDiscovery(
                "liquidations:global", "liquidations", "liquidations", "global", "", start,
            ).to_dict(),
        }
        (directory / "discovery.json").write_text(json.dumps(catalog))
        (directory / "futures_symbols.json").write_text('["tBTCF0:USTF0"]')

    def fetch(chunks, out_dir, **kwargs):
        assert not kwargs["release_repo"]
        chunk, = chunks
        event = ["pos", 10, start + 1000, None, "tBTCF0:USTF0", 1.0, 2.0, None, 1, 1, None, 1.0]
        write_raw_chunk_parquet(chunk, [event], out_dir)
        return {"completed": [chunk.chunk_id]}

    def unexpected_github(*_args, **_kwargs):
        raise AssertionError("GitHub Release was used by the Kaggle checkpoint path")

    monkeypatch.setattr(cli, "cmd_discover", discover)
    monkeypatch.setattr(cli, "_run_worker_loop", fetch)
    monkeypatch.setattr(cli, "ensure_named_release", unexpected_github)
    monkeypatch.setattr(cli, "ensure_checkpoint_release", unexpected_github)
    monkeypatch.setattr(cli, "upload_checkpoint_files", unexpected_github)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    options = ["--checkpoint-dataset", ref]
    cli.main([
        "prepare-backfill", "--repo", "owner/repo", "--work-dir", str(prepared),
        "--start-utc", str(start), "--end-utc", str(end), *options,
    ])
    manifest = prepared / "tasks_manifest.json"
    ids = [row["chunk_id"] for row in json.loads(manifest.read_bytes())["chunks"]]
    cli.main([
        "run-worker", "--manifest", str(tmp_path / "worker" / "tasks_manifest.json"),
        "--out-dir", str(tmp_path / "raw-worker"), "--checkpoint-slot", "1",
        "--chunk-ids", ",".join(ids), *options,
    ])
    coord = tmp_path / "coord"
    cli.main([
        "orchestrate-backfill", "--repo", "owner/repo", "--manifest", str(manifest),
        "--work-dir", str(coord), "--max-gh-workers", "1", "--max-runtime-minutes", "1",
        *options,
    ])
    assert json.loads((coord / "backfill_status.json").read_bytes())["complete"]
    cli.main([
        "build-lakehouse", "--raw-dir", str(tmp_path / "restored-raw"),
        "--tasks-manifest", str(manifest), "--discovery-json", str(prepared / "discovery.json"),
        "--futures-json", str(prepared / "futures_symbols.json"), "--out-dir", str(staged),
        "--checkpoint-gh-slots", "1", *options,
    ])
    events = read_vortex_table(staged / "data" / "liquidations" / "2021.vortex").to_pylist()
    assert len(events) == 1 and events[0]["is_futures"] is True


def test_sync_and_publication_restore_from_kaggle(tmp_path, fake_kaggle):
    from bfx_lakehouse.chunks import ChunkSpec
    from bfx_lakehouse.publication import PublicationJournal
    from bfx_lakehouse.sync_checkpoint import SyncCheckpoints

    module, datasets, _ = fake_kaggle
    baseline = {"version": 1}
    store = module.KaggleCheckpointStore("owner/checkpoints-sync")
    chunk = ChunkSpec("c1", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 0, 10, 3)
    first = SyncCheckpoints(tmp_path / "run", baseline, dataset_ref="owner/public", store=store)
    first.freeze_end(10)
    first.register_chunks([chunk])
    first.save(chunk, [[1, 5]], 2, [])
    assert len(datasets[store.ref]) == 1
    first.flush()
    resumed = SyncCheckpoints(
        tmp_path / "resumed", baseline, dataset_ref="owner/public",
        store=module.KaggleCheckpointStore(store.ref),
    )
    assert resumed.freeze_end(20) == 10
    resumed.register_chunks([chunk])
    assert resumed.load(chunk) == ([[1, 5]], 2, [], False)
    journal_ref = "owner/checkpoints-publication"
    first_journal = PublicationJournal(
        tmp_path / "publish", "owner/public", store=module.KaggleCheckpointStore(journal_ref)
    )
    candidate = {"version": 2}
    first_journal.record(baseline, candidate, 2)
    first_journal.begin(baseline, candidate, 2)
    restored = PublicationJournal(
        tmp_path / "recover", "owner/public", store=module.KaggleCheckpointStore(journal_ref)
    )
    assert restored.pending(baseline, 2)
    assert restored.matches(baseline, candidate, 2)
