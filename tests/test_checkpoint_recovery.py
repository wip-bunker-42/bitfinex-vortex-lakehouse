import hashlib
import json
import subprocess
from pathlib import Path

import httpx
import pytest

from bfx_lakehouse import checkpoint
from bfx_lakehouse.chunks import ChunkSpec

CHUNK = ChunkSpec("c1", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 0, 10, 3)


@pytest.fixture
def release(monkeypatch):
    assets = {}

    def upload(args):
        assert args[:2] == ["release", "upload"]
        tag, sources = args[2], args[5:]
        for source in map(Path, sources):
            key = tag, source.name
            if key in assets:
                raise subprocess.CalledProcessError(1, args, stderr="already exists")
            assets[key] = source.read_bytes()
        return ""

    def download(_repo, tag, dest, name):
        if (tag, name) in assets:
            (dest / name).write_bytes(assets[tag, name])

    monkeypatch.setattr(checkpoint, "_run_gh", upload)
    monkeypatch.setattr(checkpoint, "download_release_asset_matches", download)
    return assets


def test_different_fetch_can_complete_after_orphaned_upload(tmp_path, release):
    tag = checkpoint.checkpoint_shard_tag("run", CHUNK.chunk_id)
    old_path, _ = checkpoint.write_raw_chunk_parquet(CHUNK, [[1, 9]], tmp_path / "old")
    release[tag, "c1.parquet"] = old_path.read_bytes()
    paths = checkpoint.write_raw_chunk_parquet(CHUNK, [[1, 10]], tmp_path / "retry")

    checkpoint.upload_checkpoint_files("owner/repo", "run", list(paths), chunk_id="c1")

    receipt = json.loads(release[tag, "c1.meta.json"])
    payload = release[tag, receipt["payload_name"]]
    assert hashlib.sha256(payload).hexdigest() == receipt["sha256"]
    assert payload == paths[0].read_bytes()
    assert release[tag, "c1.parquet"] == old_path.read_bytes()


def test_duplicate_accepts_verified_legacy_receipt_with_extra_priority(tmp_path, release):
    tag = checkpoint.checkpoint_shard_tag("run", CHUNK.chunk_id)
    parquet, meta = checkpoint.write_raw_chunk_parquet(CHUNK, [[1, 9]], tmp_path)
    first = {**json.loads(meta.read_bytes()), "priority": 3}
    release[tag, parquet.name] = parquet.read_bytes()
    release[tag, meta.name] = json.dumps(first).encode()

    checkpoint.upload_checkpoint_files("owner/repo", "run", [parquet, meta], chunk_id="c1")

    assert json.loads(release[tag, meta.name]) == first


def test_release_upload_waits_for_github_primary_quota_reset(monkeypatch):
    upload = ["gh", "release", "upload", "run", "-R", "owner/repo", "receipt.json"]
    attempts = []
    waits = []

    def gh(args, *, check=False, **_kwargs):
        if args[:3] == ["gh", "api", "rate_limit"]:
            return subprocess.CompletedProcess(args, 0, "[0, 1090]", "")
        assert args == upload
        attempts.append(args)
        if len(attempts) == 1:
            result = subprocess.CompletedProcess(
                args, 1, "", "gh: API rate limit exceeded for installation ID (HTTP 403)"
            )
            if check:
                result.check_returncode()
            return result
        return subprocess.CompletedProcess(args, 0, "uploaded", "")

    monkeypatch.setattr(checkpoint.subprocess, "run", gh)
    monkeypatch.setattr(checkpoint.time, "time", lambda: 1000)
    monkeypatch.setattr(checkpoint.time, "sleep", waits.append)
    assert checkpoint._run_gh(upload[1:]) == "uploaded"
    assert len(attempts) == 2
    assert waits == [92]


def test_github_api_respects_secondary_retry_after_without_retrying_a_permission_error(
    monkeypatch,
):
    command = ["gh", "api", "-i", "repos/owner/repo/releases"]
    responses = iter([
        ("HTTP/2 429 Too Many Requests\nRetry-After: 121\n\n{}", "gh: (HTTP 429)"),
        ("", "gh: Resource not accessible by integration (HTTP 403)"),
    ])
    waits = []

    def gh(args, *, check=False, **_kwargs):
        assert args == command
        stdout, stderr = next(responses)
        result = subprocess.CompletedProcess(args, 1, stdout, stderr)
        if check:
            result.check_returncode()
        return result

    monkeypatch.setattr(checkpoint.subprocess, "run", gh)
    monkeypatch.setattr(checkpoint.time, "sleep", waits.append)
    with pytest.raises(subprocess.CalledProcessError, match="Resource not accessible"):
        checkpoint._run_gh(command[1:])
    assert waits == [121]


def test_coordinator_preserves_github_quota_for_workers_already_running(monkeypatch):
    budgets = iter(["[151, 1090]", "[120, 1090]"])

    def gh(args, **_kwargs):
        assert args[:3] == ["gh", "api", "rate_limit"]
        return subprocess.CompletedProcess(args, 0, next(budgets), "")

    monkeypatch.setattr(checkpoint.subprocess, "run", gh)
    monkeypatch.setattr(checkpoint.time, "time", lambda: 1000)
    assert checkpoint.github_quota_pause_seconds() == 0
    assert checkpoint.github_quota_pause_seconds() == 92


def test_manifest_download_retries_and_reuses_verified_public_assets(tmp_path, monkeypatch):
    parquet, meta = checkpoint.write_raw_chunk_parquet(CHUNK, [[1, 9]], tmp_path / "source")
    tag = checkpoint.checkpoint_shard_tag("run", CHUNK.chunk_id)
    streams = {parquet.name: parquet.read_bytes(), meta.name: meta.read_bytes(), "junk": b"junk"}
    entries = [
        {
            "id": index,
            "state": "uploaded",
            "name": name,
            "size": len(data),
            "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "browser_download_url": f"https://github.com/owner/repo/releases/download/{tag}/{name}",
        }
        for index, (name, data) in enumerate(streams.items(), 1)
    ]

    def gh(args, **_kwargs):
        assert args[:2] == ["gh", "api"]
        if "/releases/tags/" in args[2]:
            return subprocess.CompletedProcess(args, 0, "1", "")
        return subprocess.CompletedProcess(
            args, 0, 'HTTP/2 200 OK\nETag: "test"\n\n' + json.dumps(entries), ""
        )

    downloads = []

    def serve(request):
        name = request.url.path.rsplit("/", 1)[-1]
        assert name != "junk" and "Authorization" not in request.headers
        downloads.append(name)
        if downloads.count(name) == 1 and name == parquet.name:
            return httpx.Response(503)
        return httpx.Response(200, content=streams[name])

    make_client = httpx.Client
    monkeypatch.setattr(checkpoint.subprocess, "run", gh)
    monkeypatch.setattr(
        httpx, "Client",
        lambda **kwargs: make_client(transport=httpx.MockTransport(serve), **kwargs),
    )

    poller = checkpoint.CheckpointPoller("owner/repo", "run", target_chunk_ids=["c1"])
    assert poller.verified_completed([CHUNK], tmp_path / "coordinator") == {"c1"}
    assert downloads == [meta.name]

    target = tmp_path / "assembled"
    checkpoint.download_manifested_checkpoints("owner/repo", "run", target, [CHUNK])
    assert checkpoint.read_raw_chunk_parquet(target / parquet.name) == [[1, 9]]
    assert downloads == [meta.name, meta.name, parquet.name, parquet.name]
    checkpoint.download_manifested_checkpoints("owner/repo", "run", target, [CHUNK])
    assert len(downloads) == 4


@pytest.mark.parametrize("private", [True, False])
def test_authenticated_fallback_only_for_private_release(tmp_path, monkeypatch, private):
    content = b"checkpoint"
    asset = {
        "name": "c1.meta.json",
        "size": len(content),
        "digest": "sha256:" + hashlib.sha256(content).hexdigest(),
        "browser_download_url": "https://github.com/owner/probe/releases/download/run/c1.meta.json",
    }
    target = tmp_path / asset["name"]
    calls = []

    def gh(args):
        calls.append(args[:2])
        if args[0] == "api":
            assert args[1:] == ["repos/owner/probe", "--jq", ".private"]
            return json.dumps(private)
        assert args[:6] == ["release", "download", "run", "-R", "owner/probe", "--pattern"]
        assert args[6] == asset["name"]
        Path(args[8]).write_bytes(content)
        return ""

    monkeypatch.setattr(checkpoint, "_run_gh", gh)
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(404))) as client:
        if private:
            checkpoint._fetch_public_asset(client, "owner/probe", "run", asset, target)
            assert target.read_bytes() == content
            assert calls[-1] == ["release", "download"]
        else:
            with pytest.raises(httpx.HTTPStatusError):
                checkpoint._fetch_public_asset(client, "owner/probe", "run", asset, target)
            assert not target.exists()
            assert calls == [["api", "repos/owner/probe"]]
