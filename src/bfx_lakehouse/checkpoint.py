"""Parquet + SHA256 checkpoint serialization and GitHub Release asset persistence."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from bfx_lakehouse.chunks import ChunkSpec


def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _row_ts_ms(endpoint_family: str, row: list) -> int:
    if endpoint_family == "liquidations":
        return int(row[2])
    return int(row[0])


def write_raw_chunk_parquet(
    chunk: ChunkSpec,
    rows: list[list],
    out_dir: Path,
    ms_overflow_warnings: int = 0,
    overflow_timestamps_ms: list[int] | None = None,
) -> tuple[Path, Path]:
    """Atomically persist raw fetched rows as Parquet + verified .meta.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / f"{chunk.chunk_id}.parquet"
    meta_path = out_dir / f"{chunk.chunk_id}.meta.json"
    tmp_pq = out_dir / f".{chunk.chunk_id}.parquet.tmp"
    tmp_meta = out_dir / f".{chunk.chunk_id}.meta.json.tmp"

    ts_list = [_row_ts_ms(chunk.endpoint_family, r) for r in rows]
    payloads = [json.dumps(r, separators=(",", ":")) for r in rows]

    table = pa.table(
        {
            "ts_ms": pa.array(ts_list, type=pa.int64()),
            "payload_json": pa.array(payloads, type=pa.string()),
        }
    )
    pq.write_table(table, tmp_pq, compression="zstd")
    tmp_pq.replace(pq_path)

    overflow_ts = sorted({int(x) for x in (overflow_timestamps_ms or [])})
    eff_warnings = max(int(ms_overflow_warnings), len(overflow_ts))
    meta = {
        "chunk_id": chunk.chunk_id,
        "series_id": chunk.series_id,
        "endpoint_family": chunk.endpoint_family,
        "bucket": chunk.bucket,
        "symbol": chunk.symbol,
        "extra": chunk.extra,
        "start_ms": chunk.start_ms,
        "end_ms": chunk.end_ms,
        "status": "COMPLETE",
        "row_count": len(rows),
        "min_ts_ms": min(ts_list) if ts_list else None,
        "max_ts_ms": max(ts_list) if ts_list else None,
        "ms_overflow_warnings": eff_warnings,
        "overflow_timestamps_ms": overflow_ts,
        "coverage_complete": eff_warnings == 0,
        "sha256": sha256_file(pq_path),
    }
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return pq_path, meta_path


def read_raw_chunk_parquet(parquet_path: Path, expected_sha256: str | None = None) -> list[list]:
    """Read raw row arrays back from a chunk Parquet file with optional SHA256 verification."""
    if expected_sha256 is not None:
        actual = sha256_file(parquet_path)
        if actual != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {parquet_path}: expected {expected_sha256}, got {actual}"
            )
    table = pq.read_table(parquet_path, columns=["payload_json"])
    return [json.loads(val) for val in table["payload_json"].to_pylist()]


def write_partial_chunk_parquet(
    chunk: ChunkSpec,
    rows: list[list],
    cursor_ms: int,
    overflow_timestamps_ms: list[int],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Atomically persist incomplete mid-chunk pages + next cursor for cross-worker resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / f"{chunk.chunk_id}.part.parquet"
    meta_path = out_dir / f"{chunk.chunk_id}.part.meta.json"
    tmp_pq = out_dir / f".{chunk.chunk_id}.part.parquet.tmp"
    tmp_meta = out_dir / f".{chunk.chunk_id}.part.meta.json.tmp"

    ts_list = [_row_ts_ms(chunk.endpoint_family, r) for r in rows]
    payloads = [json.dumps(r, separators=(",", ":")) for r in rows]
    table = pa.table(
        {
            "ts_ms": pa.array(ts_list, type=pa.int64()),
            "payload_json": pa.array(payloads, type=pa.string()),
        }
    )
    pq.write_table(table, tmp_pq, compression="zstd")
    tmp_pq.replace(pq_path)

    overflow_ts = sorted({int(x) for x in overflow_timestamps_ms})
    meta = {
        "chunk_id": chunk.chunk_id,
        "series_id": chunk.series_id,
        "endpoint_family": chunk.endpoint_family,
        "start_ms": chunk.start_ms,
        "end_ms": chunk.end_ms,
        "status": "PARTIAL",
        "coverage_complete": False,
        "cursor_ms": int(cursor_ms),
        "row_count": len(rows),
        "overflow_timestamps_ms": overflow_ts,
        "sha256": sha256_file(pq_path),
    }
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return pq_path, meta_path


def read_partial_chunk_state(
    chunk_id: str, meta_dir: Path
) -> tuple[list[list], int, list[int]] | None:
    """Load verified partial chunk rows + resume cursor if present."""
    for meta_path in sorted(meta_dir.rglob(f"{chunk_id}.part.meta.json")):
        pq_path = meta_path.with_name(f"{chunk_id}.part.parquet")
        if not pq_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "PARTIAL" or "cursor_ms" not in meta:
            continue
        try:
            rows = read_raw_chunk_parquet(pq_path, expected_sha256=meta.get("sha256"))
        except ValueError:
            continue
        return (
            rows,
            int(meta["cursor_ms"]),
            [int(x) for x in meta.get("overflow_timestamps_ms", [])],
        )
    return None


def clear_partial_chunk_files(chunk_id: str, out_dir: Path) -> None:
    """Remove local .part.* files once the full chunk is COMPLETE."""
    for suffix in (".part.parquet", ".part.meta.json"):
        p = out_dir / f"{chunk_id}{suffix}"
        if p.exists():
            p.unlink()


def read_completed_chunk_metadata(meta_dir: Path) -> dict[str, dict]:
    """Load all COMPLETE chunk metadata JSON files from a directory tree."""
    completed: dict[str, dict] = {}
    if not meta_dir.exists():
        return completed
    for path in sorted(meta_dir.rglob("*.meta.json")):
        if path.name.endswith(".part.meta.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") == "COMPLETE" and "chunk_id" in data:
            completed[data["chunk_id"]] = data
    return completed


class GitHubCommandError(subprocess.CalledProcessError):
    def __str__(self) -> str:
        return f"{super().__str__()} {self.stderr or ''}".strip()


def _github_core_budget() -> tuple[int, int] | None:
    proc = subprocess.run(
        ["gh", "api", "rate_limit", "--jq", ".resources.core | [.remaining, .reset]"],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        try:
            remaining, reset = json.loads(proc.stdout)
        except (ValueError, TypeError):
            return None
        if type(remaining) is int and type(reset) is int:
            return remaining, reset
    return None


def _seconds_until_reset(reset: int) -> int:
    return max(0, reset - int(time.time()) + 2)


def github_quota_pause_seconds() -> int:
    """Keep a reserve of API requests for workers that already have assignments."""
    budget = _github_core_budget()
    return _seconds_until_reset(budget[1]) if budget and budget[0] <= 150 else 0


def _github_retry_delay(proc: subprocess.CompletedProcess[str], attempt: int) -> int:
    status, headers, body = _split_http_headers_body(proc.stdout or "")
    diagnostic = f"{proc.stderr or ''} {body}".lower()
    if status is None:
        match = re.search(r"\(http (\d{3})\)", diagnostic)
        status = int(match.group(1)) if match else None
    retry_after = headers.get("retry-after", "")
    exhausted = headers.get("x-ratelimit-remaining") == "0"
    limited = status == 429 or (
        status in {None, 403}
        and (exhausted or retry_after.isdigit() or re.search(r"rate[ -]limit", diagnostic))
    )
    if limited:
        reset = headers.get("x-ratelimit-reset", "")
        delay = int(retry_after) if retry_after.isdigit() else 0
        if exhausted and reset.isdigit():
            return max(1, delay, _seconds_until_reset(int(reset)))
        if retry_after.isdigit():
            return max(1, delay)
        if "secondary" not in diagnostic:
            budget = _github_core_budget()
            if budget and budget[0] == 0:
                return max(1, _seconds_until_reset(budget[1]))
        return 60 * 2**attempt
    if status in {408, 500, 502, 503, 504}:
        return 2**attempt
    return 0


def _gh_process(args: list[str]) -> subprocess.CompletedProcess[str]:
    stop = time.monotonic() + 15 * 60
    for attempt in range(4):
        proc = subprocess.run(["gh", *args], capture_output=True, text=True)
        if proc.returncode == 0 or attempt == 3:
            return proc
        delay = _github_retry_delay(proc, attempt)
        if not delay or time.monotonic() + delay > stop:
            return proc
        print(f"[warn] Temporary GitHub error. Retrying in {delay}s.", file=sys.stderr)
        time.sleep(delay)
    raise AssertionError("GitHub command retry loop exhausted")


def _run_gh(args: list[str]) -> str:
    proc = _gh_process(args)
    if proc.returncode:
        raise GitHubCommandError(proc.returncode, proc.args, proc.stdout, proc.stderr)
    return proc.stdout


CHECKPOINT_SHARDS = 32


def checkpoint_shard_tag(base_tag: str, chunk_id: str) -> str:
    """Distribute chunk assets across 32 shard releases."""
    shard = int(hashlib.sha1(chunk_id.encode()).hexdigest(), 16) % CHECKPOINT_SHARDS
    return f"{base_tag}-{shard}"


def all_checkpoint_tags(base_tag: str) -> list[str]:
    """Return base tag plus all chunk shard release tags."""
    return [base_tag, *(f"{base_tag}-{i}" for i in range(CHECKPOINT_SHARDS))]


def shard_tags_for_chunks(base_tag: str, chunk_ids: list[str] | set[str]) -> list[str]:
    """Return only the shard release tags mapped to the supplied chunk IDs."""
    return sorted({checkpoint_shard_tag(base_tag, cid) for cid in chunk_ids})


def ensure_checkpoint_release(repo: str, tag: str = "checkpoints-v1") -> None:
    """Create base and shard prerelease tags if missing on GitHub."""
    for rel_tag in all_checkpoint_tags(tag):
        ensure_named_release(repo, rel_tag, "Rolling backfill raw chunk checkpoints")


def ensure_named_release(repo: str, tag: str, notes: str) -> None:
    check = _gh_process(["release", "view", tag, "-R", repo, "--json", "tagName"])
    if check.returncode == 0:
        return
    if "release not found" not in check.stderr.lower():
        raise RuntimeError(f"Failed checking release {tag}: {check.stderr}")
    _run_gh([
        "release", "create", tag, "-R", repo, "--prerelease", "--title", tag, "--notes", notes,
    ])


def _split_http_headers_body(raw: str) -> tuple[int | None, dict[str, str], str]:
    sep = "\r\n\r\n" if "\r\n\r\n" in raw else ("\n\n" if "\n\n" in raw else "")
    if not sep or not raw.lstrip().startswith("HTTP/"):
        return None, {}, raw
    head, body = raw.split(sep, 1)
    lines = [line.strip() for line in head.splitlines() if line.strip()]
    status: int | None = None
    if lines:
        parts = lines[0].split()
        if len(parts) >= 2 and parts[1].isdigit():
            status = int(parts[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers, body


class CheckpointPoller:
    """Refresh a bounded group of releases and cache each page independently."""

    def __init__(
        self,
        repo: str,
        tag: str = "checkpoints-v1",
        target_chunk_ids: list[str] | set[str] | None = None,
        tags_per_poll: int | None = None,
    ) -> None:
        self.repo = repo
        self.tag = tag
        self.tags = (
            shard_tags_for_chunks(tag, target_chunk_ids)
            if target_chunk_ids is not None
            else all_checkpoint_tags(tag)
        )
        self._rel_ids: dict[str, str] = {}
        self._pages: dict[tuple[str, int], tuple[str, list]] = {}
        self._assets_by_tag: dict[str, set[str]] = {}
        self._asset_details: dict[str, dict[str, dict]] = {}
        self._verified: dict[str, tuple[dict, dict]] = {}
        self._tags_per_poll = tags_per_poll
        self._next_tag = 0

    def _resolve_release_id(self, rel_tag: str) -> str:
        cached = self._rel_ids.get(rel_tag)
        if cached is not None:
            return cached
        id_proc = _gh_process(["api", f"repos/{self.repo}/releases/tags/{rel_tag}", "--jq", ".id"])
        rel_id = id_proc.stdout.strip()
        if id_proc.returncode != 0 or not rel_id:
            diagnostic = id_proc.stderr.lower()
            if "http 404" in diagnostic or "release not found" in diagnostic:
                raise CheckpointReleaseNotFound(rel_tag)
            raise RuntimeError(
                f"Failed resolving release {rel_tag} on {self.repo}: {id_proc.stderr}"
            )
        self._rel_ids[rel_tag] = rel_id
        return rel_id

    def _poll_tag(self, rel_tag: str) -> set[str]:
        rel_id = self._resolve_release_id(rel_tag)
        names: set[str] = set()
        details: dict[str, dict] = {}
        page = 1
        while True:
            key = (rel_tag, page)
            cached = self._pages.get(key)
            target = f"repos/{self.repo}/releases/{rel_id}/assets?per_page=100&page={page}"
            cmd = ["api", "-i", target]
            if cached and cached[0]:
                cmd.extend(["-H", f"If-None-Match: {cached[0]}"])
            result = _gh_process(cmd)
            status, headers, body = _split_http_headers_body(result.stdout)
            if status == 304 and cached is not None:
                assets = cached[1]
            else:
                if result.returncode or status != 200:
                    raise RuntimeError(
                        f"Failed listing assets for release {rel_tag}: "
                        f"{result.stderr or result.stdout}"
                    )
                assets = json.loads(body)
                if not isinstance(assets, list):
                    raise RuntimeError(f"Invalid release asset listing for {rel_tag}")
                self._pages[key] = (headers.get("etag", ""), assets)
            names.update(
                str(item["name"]) for item in assets if isinstance(item, dict) and "name" in item
            )
            details.update(
                (item["name"], item)
                for item in assets if isinstance(item, dict) and "name" in item
            )
            if len(assets) < 100:
                break
            page += 1
        self._assets_by_tag[rel_tag] = names
        self._asset_details[rel_tag] = details
        return names

    def poll(self) -> set[str]:
        if len(self._assets_by_tag) < len(self.tags) or self._tags_per_poll is None:
            tags = self.tags
        else:
            count = min(len(self.tags), self._tags_per_poll)
            tags = (self.tags + self.tags)[self._next_tag:self._next_tag + count]
            if self.tags:
                self._next_tag = (self._next_tag + count) % len(self.tags)
        for rel_tag in tags:
            self._poll_tag(rel_tag)
        return set().union(*self._assets_by_tag.values())

    def verified_completed(
        self, chunks: Iterable[ChunkSpec], cache_dir: Path, *, assets: set[str] | None = None,
    ) -> set[str]:
        """Count authoritative receipts whose matching, uploaded payload has a verified digest."""
        names = self.poll() if assets is None else assets
        candidates = [chunk for chunk in chunks if f"{chunk.chunk_id}.meta.json" in names]
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            def verify(chunk: ChunkSpec) -> str | None:
                tag = checkpoint_shard_tag(self.tag, chunk.chunk_id)
                listed = self._asset_details.get(tag, {})
                receipt_name = f"{chunk.chunk_id}.meta.json"
                receipt_asset = listed.get(receipt_name)
                if not _is_uploaded(receipt_asset):
                    return None
                cached = self._verified.get(chunk.chunk_id)
                if cached and cached[0] == receipt_asset:
                    receipt = cached[1]
                else:
                    receipt_path = cache_dir / receipt_name
                    _fetch_public_asset(client, self.repo, tag, receipt_asset, receipt_path)
                    receipt = _read_complete_receipt(receipt_path, chunk)
                    self._verified[chunk.chunk_id] = (receipt_asset, receipt)
                payload_name = _payload_name(receipt)
                payload = listed.get(payload_name)
                if not _is_uploaded(payload):
                    return None
                digest = _github_sha256(payload)
                if digest and digest != receipt["sha256"]:
                    raise ValueError(f"GitHub checkpoint digest disagrees with {receipt_name}")
                if digest is None:
                    _fetch_public_asset(
                        client, self.repo, tag, payload, cache_dir / payload_name, receipt["sha256"]
                    )
                return chunk.chunk_id

            with ThreadPoolExecutor(max_workers=8) as pool:
                return {cid for cid in pool.map(verify, candidates) if cid is not None}


def _is_uploaded(asset: dict | None) -> bool:
    return bool(asset and asset.get("state", "uploaded") == "uploaded")


def _github_sha256(asset: dict) -> str | None:
    match = re.fullmatch(r"sha256:([a-f0-9]{64})", asset.get("digest") or "")
    return match.group(1) if match else None


def _fetch_public_asset(
    client: httpx.Client, repo: str, tag: str, asset: dict, target: Path,
    expected_sha: str | None = None,
) -> None:
    """Prefer the public asset URL and authenticate for confirmed private repositories."""
    digest = expected_sha or _github_sha256(asset)
    size = asset.get("size")
    url = asset.get("browser_download_url", "")
    parts = urlsplit(url)
    path = f"/{repo}/releases/download/{tag}/{asset['name']}"
    if (
        parts.scheme != "https" or parts.netloc != "github.com"
        or unquote(parts.path) != path or parts.query or parts.fragment
    ):
        raise ValueError(f"Unexpected public GitHub download URL for {asset['name']}")
    if (
        digest and target.is_file()
        and (size is None or target.stat().st_size == size)
        and sha256_file(target) == digest
    ):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.download")
    try:
        for attempt in range(4):
            try:
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as out:
                        for block in response.iter_bytes():
                            out.write(block)
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                delay = 2**attempt
                if isinstance(exc, httpx.HTTPStatusError):
                    if (
                        exc.response.status_code == 404
                        and _run_gh(["api", f"repos/{repo}", "--jq", ".private"]).strip() == "true"
                    ):
                        name = asset["name"]
                        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                            raise ValueError("Unsafe private checkpoint asset name") from exc
                        _run_gh([
                            "release", "download", tag, "-R", repo, "--pattern", name,
                            "--output", str(tmp), "--clobber",
                        ])
                        break
                    if exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                        raise
                    after = exc.response.headers.get("retry-after", "")
                    if after.isdigit():
                        delay = max(delay, int(after))
                if attempt == 3 or delay > 60:
                    raise
                time.sleep(delay)
        if size is not None and tmp.stat().st_size != size:
            raise ValueError(f"GitHub checkpoint has unexpected length: {asset['name']}")
        if digest and sha256_file(tmp) != digest:
            raise ValueError(f"GitHub checkpoint failed SHA256 verification: {asset['name']}")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def _read_complete_receipt(path: Path, chunk: ChunkSpec) -> dict:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    return validate_complete_receipt(receipt, chunk)


def validate_complete_receipt(receipt: dict, chunk: ChunkSpec) -> dict:
    identity = chunk.to_dict()
    identity.pop("priority")
    if receipt.get("status") != "COMPLETE" or any(
        receipt.get(key) != value for key, value in identity.items()
    ):
        raise ValueError(f"Checkpoint receipt does not match requested chunk {chunk.chunk_id}")
    if not re.fullmatch(r"[a-f0-9]{64}", receipt.get("sha256", "")):
        raise ValueError(f"Missing or invalid checkpoint SHA256 for {chunk.chunk_id}")
    _payload_name(receipt)
    if type(receipt.get("row_count")) is not int or receipt["row_count"] < 0:
        raise ValueError(f"Invalid checkpoint row count for {chunk.chunk_id}")
    first, last = receipt.get("min_ts_ms"), receipt.get("max_ts_ms")
    if receipt["row_count"] == 0:
        valid_range = first is None and last is None
    else:
        valid_range = (
            type(first) is int and type(last) is int
            and chunk.start_ms <= first <= last < chunk.end_ms
        )
    if not valid_range:
        raise ValueError(f"Invalid checkpoint timestamp range for {chunk.chunk_id}")
    return receipt


def _payload_name(receipt: dict) -> str:
    cid = receipt["chunk_id"]
    payload = receipt.get("payload_name")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", cid):
        raise ValueError("Unsafe checkpoint identifier")
    if payload is not None and payload != f"{cid}.{receipt['sha256']}.parquet":
        raise ValueError(f"Invalid checkpoint payload reference for {cid}")
    return payload or f"{cid}.parquet"


def download_manifested_checkpoints(
    repo: str, tag: str, dest_dir: Path, chunks: list[ChunkSpec],
) -> None:
    """Materialize only verified manifest pairs, retaining intact local files across retries."""
    poller = CheckpointPoller(repo, tag, target_chunk_ids={chunk.chunk_id for chunk in chunks})
    poller.poll()
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        def download(chunk: ChunkSpec) -> None:
            rel_tag = checkpoint_shard_tag(tag, chunk.chunk_id)
            assets = poller._asset_details.get(rel_tag, {})
            receipt_path = dest_dir / f"{chunk.chunk_id}.meta.json"
            asset = assets.get(receipt_path.name)
            if not _is_uploaded(asset):
                raise RuntimeError(f"Missing completed checkpoint receipt for {chunk.chunk_id}")
            _fetch_public_asset(client, repo, rel_tag, asset, receipt_path)
            receipt = _read_complete_receipt(receipt_path, chunk)
            payload_name = _payload_name(receipt)
            payload = assets.get(payload_name)
            if not _is_uploaded(payload):
                raise RuntimeError(f"Missing checkpoint payload for {chunk.chunk_id}")
            target = dest_dir / f"{chunk.chunk_id}.parquet"
            _fetch_public_asset(client, repo, rel_tag, payload, target, receipt["sha256"])
            if pq.ParquetFile(target).metadata.num_rows != receipt["row_count"]:
                raise ValueError(f"Checkpoint row count mismatch for {chunk.chunk_id}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(download, chunks))


class CheckpointReleaseNotFound(RuntimeError):
    """The requested GitHub release does not exist."""


def download_public_release_matches(repo: str, tag: str, dest: Path, pattern: str) -> None:
    """Read the matching public files with one paged lookup of release metadata."""
    poller = CheckpointPoller(repo, tag)
    try:
        names = poller._poll_tag(tag)
    except CheckpointReleaseNotFound:
        return
    assets = poller._asset_details[tag]
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        matches = [
            name for name in sorted(names)
            if fnmatch.fnmatchcase(name, pattern) and _is_uploaded(assets[name])
        ]
        for name in matches:
            if name != Path(name).name or "/" in name or "\\" in name:
                raise ValueError("Unsafe checkpoint asset name")
            _fetch_public_asset(client, repo, tag, assets[name], dest / name)


def list_checkpoint_assets(
    repo: str,
    tag: str = "checkpoints-v1",
    target_chunk_ids: list[str] | set[str] | None = None,
) -> set[str]:
    """List asset names across relevant checkpoint releases, raising on API/quota errors."""
    return CheckpointPoller(repo, tag, target_chunk_ids=target_chunk_ids).poll()


def upload_checkpoint_files(
    repo: str,
    tag: str,
    files: list[Path],
    chunk_id: str | None = None,
    clobber: bool = False,
) -> None:
    """Upload data files before .meta.json receipt so receipts only exist once data is durable."""
    if not files:
        return
    target_tag = checkpoint_shard_tag(tag, chunk_id) if chunk_id else tag
    if chunk_id and not clobber:
        by_name = {path.name: path for path in files}
        receipt_path = by_name.get(f"{chunk_id}.meta.json")
        payload = by_name.get(f"{chunk_id}.parquet")
        if receipt_path and payload:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("status") == "COMPLETE":
                _upload_completed_checkpoint(repo, target_tag, chunk_id, payload, receipt)
                return
    payloads = [f for f in files if not f.name.endswith(".meta.json")]
    receipts = [f for f in files if f.name.endswith(".meta.json")]
    for batch in (payloads, receipts):
        if not batch:
            continue
        cmd = ["release", "upload", target_tag, "-R", repo]
        if clobber:
            cmd.append("--clobber")
        cmd.extend(str(f) for f in batch)
        try:
            _run_gh(cmd)
        except subprocess.CalledProcessError as exc:
            if clobber or not _asset_exists_error(exc):
                raise
            with TemporaryDirectory(prefix="checkpoint-") as tmp:
                for source in batch:
                    download_release_asset_matches(repo, target_tag, Path(tmp), source.name)
                    remote = Path(tmp) / source.name
                    if not remote.is_file() or sha256_file(remote) != sha256_file(source):
                        raise RuntimeError(f"Immutable checkpoint conflict: {source.name}") from exc


def _asset_exists_error(exc: subprocess.CalledProcessError) -> bool:
    diagnostic = f"{exc.stdout or ''}\n{exc.stderr or ''}".lower()
    return "already exists" in diagnostic or "already_exists" in diagnostic


def _upload_completed_checkpoint(
    repo: str, tag: str, chunk_id: str, payload: Path, receipt: dict,
) -> None:
    if receipt.get("chunk_id") != chunk_id or sha256_file(payload) != receipt.get("sha256"):
        raise ValueError(f"Checkpoint payload disagrees with its receipt: {chunk_id}")
    identity = {
        key: receipt[key] for key in ChunkSpec.__dataclass_fields__ if key != "priority"
    }
    chunk = ChunkSpec(priority=0, **identity)
    receipt = {key: value for key, value in receipt.items() if key != "priority"}
    receipt["payload_name"] = f"{chunk_id}.{receipt['sha256']}.parquet"
    with TemporaryDirectory(prefix="checkpoint-upload-") as tmp:
        directory = Path(tmp)
        outgoing = directory / _payload_name(receipt)
        shutil.copyfile(payload, outgoing)
        claim = directory / f"{chunk_id}.meta.json"
        claim.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        _read_complete_receipt(claim, chunk)
        if pq.ParquetFile(outgoing).metadata.num_rows != receipt["row_count"]:
            raise ValueError(f"Local checkpoint row count mismatch: {chunk_id}")
        upload_checkpoint_files(repo, tag, [outgoing])
        try:
            _run_gh(["release", "upload", tag, "-R", repo, str(claim)])
        except subprocess.CalledProcessError as exc:
            if not _asset_exists_error(exc):
                raise
            existing = directory / "winner"
            existing.mkdir()
            download_release_asset_matches(repo, tag, existing, claim.name)
            winner = _read_complete_receipt(existing / claim.name, chunk)
            name = _payload_name(winner)
            download_release_asset_matches(repo, tag, existing, name)
            winner_payload = existing / name
            if not winner_payload.is_file() or sha256_file(winner_payload) != winner["sha256"]:
                raise RuntimeError(
                    f"Existing checkpoint payload failed verification: {chunk_id}"
                ) from exc
            if pq.ParquetFile(winner_payload).metadata.num_rows != winner["row_count"]:
                raise ValueError(f"Existing checkpoint row count mismatch: {chunk_id}") from exc


def download_partial_chunk_asset(repo: str, tag: str, chunk_id: str, dest_dir: Path) -> None:
    """Best-effort download of <chunk_id>.part.* from its shard release, raising on real errors."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    rel_tag = checkpoint_shard_tag(tag, chunk_id)
    proc = _gh_process(
        [
            "release",
            "download",
            rel_tag,
            "-R",
            repo,
            "-D",
            str(dest_dir),
            "--clobber",
            "-p",
            f"{chunk_id}.part.*",
        ],
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").lower()
        if "no assets" in err or "release not found" in err:
            return
        raise RuntimeError(f"gh release download failed for partial {chunk_id}: {proc.stderr}")


def download_checkpoint_assets(
    repo: str, tag: str, dest_dir: Path, pattern: str | None = None
) -> list[Path]:
    """Download checkpoint assets across base + shard releases into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_tag in all_checkpoint_tags(tag):
        cmd = ["release", "download", rel_tag, "-R", repo, "-D", str(dest_dir), "--clobber"]
        if pattern:
            cmd.extend(["-p", pattern])
        proc = _gh_process(cmd)
        if proc.returncode != 0:
            err = (proc.stderr or "").lower()
            if "no assets" in err or "release not found" in err:
                continue
            raise RuntimeError(f"gh release download failed for {rel_tag}: {proc.stderr}")
    return sorted(dest_dir.iterdir())


def download_release_asset_matches(repo: str, tag: str, dest_dir: Path, pattern: str) -> None:
    """Download matching files from one release, distinguishing missing assets from API errors."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    result = _gh_process([
        "release", "download", tag, "-R", repo, "-D", str(dest_dir), "-p", pattern, "--clobber",
    ])
    if result.returncode and not any(
        message in result.stderr.lower() for message in ("no assets", "release not found")
    ):
        raise RuntimeError(f"Failed downloading {pattern} from {tag}: {result.stderr}")
