"""Parquet + SHA256 checkpoint serialization and GitHub Release asset persistence."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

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
        "ms_overflow_warnings": ms_overflow_warnings,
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


def read_completed_chunk_metadata(meta_dir: Path) -> dict[str, dict]:
    """Load all COMPLETE chunk metadata JSON files from a directory tree."""
    completed: dict[str, dict] = {}
    if not meta_dir.exists():
        return completed
    for path in sorted(meta_dir.rglob("*.meta.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") == "COMPLETE" and "chunk_id" in data:
            completed[data["chunk_id"]] = data
    return completed


def _run_gh(args: list[str]) -> str:
    proc = subprocess.run(
        ["gh", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


CHECKPOINT_SHARDS = 4


def checkpoint_shard_tag(base_tag: str, chunk_id: str) -> str:
    """Distribute chunk assets across shard releases to stay well under GitHub's 1,000-asset cap."""
    shard = int(hashlib.sha1(chunk_id.encode()).hexdigest(), 16) % CHECKPOINT_SHARDS
    return f"{base_tag}-{shard}"


def all_checkpoint_tags(base_tag: str) -> list[str]:
    """Return base tag plus all chunk shard release tags."""
    return [base_tag, *(f"{base_tag}-{i}" for i in range(CHECKPOINT_SHARDS))]


def ensure_checkpoint_release(repo: str, tag: str = "checkpoints-v1") -> None:
    """Create base and shard prerelease tags if missing on GitHub."""
    for rel_tag in all_checkpoint_tags(tag):
        check = subprocess.run(
            ["gh", "release", "view", rel_tag, "-R", repo],
            capture_output=True,
            text=True,
        )
        if check.returncode != 0:
            _run_gh(
                [
                    "release",
                    "create",
                    rel_tag,
                    "-R",
                    repo,
                    "--prerelease",
                    "--title",
                    rel_tag,
                    "--notes",
                    "Rolling backfill raw chunk checkpoints",
                ]
            )


def list_checkpoint_assets(repo: str, tag: str = "checkpoints-v1") -> set[str]:
    """List all asset names across base + shard releases using paginated GitHub API."""
    names: set[str] = set()
    for rel_tag in all_checkpoint_tags(tag):
        id_proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/releases/tags/{rel_tag}", "--jq", ".id"],
            capture_output=True,
            text=True,
        )
        rel_id = id_proc.stdout.strip()
        if id_proc.returncode != 0 or not rel_id:
            continue
        proc = subprocess.run(
            [
                "gh",
                "api",
                "--paginate",
                f"repos/{repo}/releases/{rel_id}/assets?per_page=100",
                "--jq",
                ".[].name",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            names.update(line.strip() for line in proc.stdout.splitlines() if line.strip())
    return names


def upload_checkpoint_files(
    repo: str, tag: str, files: list[Path], chunk_id: str | None = None
) -> None:
    """Upload completed chunk Parquet + metadata files to the appropriate GitHub Release."""
    if not files:
        return
    target_tag = checkpoint_shard_tag(tag, chunk_id) if chunk_id else tag
    _run_gh(["release", "upload", target_tag, "-R", repo, "--clobber", *(str(f) for f in files)])


def download_checkpoint_assets(
    repo: str, tag: str, dest_dir: Path, pattern: str | None = None
) -> list[Path]:
    """Download checkpoint assets across base + shard releases into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_tag in all_checkpoint_tags(tag):
        cmd = ["release", "download", rel_tag, "-R", repo, "-D", str(dest_dir), "--clobber"]
        if pattern:
            cmd.extend(["-p", pattern])
        proc = subprocess.run(["gh", *cmd], capture_output=True, text=True)
        if proc.returncode != 0:
            err = (proc.stderr or "").lower()
            if "no assets" in err or "release not found" in err:
                continue
            raise RuntimeError(f"gh release download failed for {rel_tag}: {proc.stderr}")
    return sorted(dest_dir.iterdir())
