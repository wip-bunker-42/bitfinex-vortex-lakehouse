import gzip
import json
from fnmatch import fnmatch

from bfx_lakehouse import sync_checkpoint
from bfx_lakehouse.chunks import ChunkSpec
from bfx_lakehouse.sync_checkpoint import SyncCheckpoints


def _chunk(symbol):
    return ChunkSpec(symbol, f"ohlcv:{symbol}", "candles", "candles", symbol, "", 0, 100_000, 3)


def _simulate_releases(monkeypatch):
    releases = {}

    def ensure(_repo, tag, _notes):
        releases.setdefault(tag, {})

    def upload(_repo, tag, files):
        for file in files:
            data = file.read_bytes()
            saved = releases[tag].setdefault(file.name, data)
            assert saved == data, "Cannot overwrite a published asset"
            assert len(releases[tag]) <= 1000, "GitHub's per-release asset quota"

    def download(_repo, tag, target, pattern):
        target.mkdir(parents=True, exist_ok=True)
        for name, data in releases.get(tag, {}).items():
            if fnmatch(name, pattern):
                (target / name).write_bytes(data)

    monkeypatch.setattr(sync_checkpoint, "ensure_named_release", ensure)
    monkeypatch.setattr(sync_checkpoint, "upload_checkpoint_files", upload)
    monkeypatch.setattr(sync_checkpoint, "download_release_asset_matches", download)
    monkeypatch.setattr(sync_checkpoint, "download_public_release_matches", download)
    return releases


def test_rejected_checkpoint_stays_invalid_on_fresh_runner(tmp_path, monkeypatch):
    _simulate_releases(monkeypatch)
    active, healthy = _chunk("tBTCUSD"), _chunk("tETHUSD")
    initial = SyncCheckpoints(tmp_path / "initial", {"version": 1}, "owner/repo")
    initial.freeze_end(100_000)
    initial.save(active, [], None, [], complete=True)
    initial.save(healthy, [[1, 4]], None, [], complete=True)

    initial.invalidate(active)
    retry = SyncCheckpoints(tmp_path / "retry", {"version": 1}, "owner/repo")
    assert retry.freeze_end(120_000) == 100_000
    assert retry.load(active) == ([], None, [], False)
    assert retry.load(healthy) == ([[1, 4]], None, [], True)
    retry.save(active, [[1, 9]], None, [], complete=True)

    resumed = SyncCheckpoints(tmp_path / "resumed", {"version": 1}, "owner/repo")
    resumed.freeze_end(120_000)
    assert resumed.load(active) == ([[1, 9]], None, [], True)


def test_pages_store_only_new_rows_and_survive_release_capacity_boundary(tmp_path, monkeypatch):
    remote = _simulate_releases(monkeypatch)
    chunk = _chunk("tBTCUSD")
    initial = SyncCheckpoints(tmp_path / "initial", {"version": 1}, "owner/repo")
    initial.freeze_end(100_000)
    rows = []
    for index in range(1001):
        rows.append([index, 42])
        initial.save(chunk, rows, index + 1, [], complete=False)
    initial.save(chunk, rows, None, [], complete=True)

    from_archive = [
        row
        for assets in remote.values()
        for name, data in assets.items()
        if name.endswith(".json.gz")
        for row in json.loads(gzip.decompress(data))["rows"]
    ]
    assert from_archive == rows
    retry = SyncCheckpoints(tmp_path / "retry", {"version": 1}, "owner/repo")
    retry.freeze_end(200_000)
    assert retry.load(chunk) == (rows, None, [], True)
