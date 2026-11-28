"""Dataset manifest generation, SHA256 verification, and zero-loss pre-publish gate."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from bfx_lakehouse.checkpoint import sha256_file
from bfx_lakehouse.vortex_io import read_vortex_table

STATUS_COLUMNS = (
    "bar_status",
    "row_status",
    "long_status",
    "short_status",
    "funding_status",
    "credits_status",
)
YEAR_FILE_RE = re.compile(r"(\d{4})\.vortex$")


def _count_status_eq(col: pa.ChunkedArray, target: int) -> int:
    res = pc.sum(pc.equal(col, target)).as_py()
    return int(res) if res is not None else 0


def summarize_vortex_file(rel_path: str, abs_path: Path) -> dict:
    """Inspect a Vortex partition and summarize checksum, time bounds, and status counts."""
    table = read_vortex_table(abs_path)
    min_ts_ms: int | None = None
    max_ts_ms: int | None = None
    if table.num_rows > 0 and "ts_utc" in table.column_names:
        ts_int = pc.cast(table["ts_utc"], pa.int64())
        min_val = pc.min(ts_int).as_py()
        max_val = pc.max(ts_int).as_py()
        min_ts_ms = int(min_val) if min_val is not None else None
        max_ts_ms = int(max_val) if max_val is not None else None

    observed_counts: dict[str, int] = {}
    filled_rows = 0
    missing_source_rows = 0

    found_status = False
    for col_name in STATUS_COLUMNS:
        if col_name in table.column_names:
            found_status = True
            col = table[col_name]
            observed_counts[col_name] = _count_status_eq(col, 0)
            filled_rows += _count_status_eq(col, 1)
            missing_source_rows += _count_status_eq(col, 2)

    if not found_status:
        observed_counts["total_rows"] = int(table.num_rows)
        if "exchange_alive" in table.column_names:
            alive_sum = pc.sum(table["exchange_alive"]).as_py()
            observed_counts["exchange_alive"] = int(alive_sum) if alive_sum is not None else 0

    return {
        "sha256": sha256_file(abs_path),
        "bytes": int(abs_path.stat().st_size),
        "row_count": int(table.num_rows),
        "min_ts_ms": min_ts_ms,
        "max_ts_ms": max_ts_ms,
        "observed_counts": observed_counts,
        "filled_rows": filled_rows,
        "missing_source_rows": missing_source_rows,
    }


def build_dataset_manifest(
    dataset_root: Path,
    target_end_ms: int,
    version_label: str,
    anomalies: dict[str, int] | None = None,
    unresolved_overflow_timestamps_ms: list[int] | None = None,
    collection_end_exclusive_ms: int | None = None,
) -> dict:
    """Build complete dataset manifest.json structure for all .vortex files under data/."""
    data_dir = dataset_root / "data"
    files: dict[str, dict] = {}
    if data_dir.exists():
        for abs_path in sorted(data_dir.rglob("*.vortex")):
            rel = abs_path.relative_to(dataset_root).as_posix()
            files[rel] = summarize_vortex_file(rel, abs_path)

    overflows = sorted({int(x) for x in (unresolved_overflow_timestamps_ms or [])})
    return {
        "schema_version": 1,
        "version_label": version_label,
        "generated_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_end_ms": int(target_end_ms),
        "collection_end_exclusive_ms": collection_end_exclusive_ms,
        "completeness_verified": not overflows and not bool(
            (anomalies or {}).get("liquidations_ms_overflow")
        ),
        "unresolved_overflow_timestamps_ms": overflows,
        "file_count": len(files),
        "total_bytes": sum(info["bytes"] for info in files.values()),
        "total_rows": sum(info["row_count"] for info in files.values()),
        "anomalies": dict(anomalies or {}),
        "files": files,
    }


def _file_year(rel_path: str) -> int | None:
    m = YEAR_FILE_RE.search(rel_path)
    return int(m.group(1)) if m else None


def validate_zero_loss_upgrade(
    prev_manifest: dict | None,
    new_manifest: dict,
    dataset_root: Path,
    active_year: int | None = None,
) -> list[str]:
    """Validate that no historical files vanished, corrupted, or shrunk before Kaggle publish."""
    errors: list[str] = []
    new_files: dict[str, dict] = new_manifest.get("files", {})

    if not new_files:
        errors.append("New manifest contains zero .vortex files")
        return errors

    for rel_path, info in new_files.items():
        abs_path = dataset_root / rel_path
        if not abs_path.exists():
            errors.append(f"Missing staged file on disk: {rel_path}")
            continue
        try:
            tbl = read_vortex_table(abs_path)
            if tbl.num_rows != info["row_count"]:
                errors.append(
                    f"Row count mismatch in {rel_path}: manifest={info['row_count']} "
                    f"actual={tbl.num_rows}"
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Corrupt or unreadable Vortex file {rel_path}: {exc}")

    if not prev_manifest or not prev_manifest.get("files"):
        return errors

    prev_files: dict[str, dict] = prev_manifest["files"]
    for rel_path, prev_info in prev_files.items():
        if rel_path not in new_files:
            errors.append(f"Historical partition missing in new staging: {rel_path}")
            continue
        new_info = new_files[rel_path]
        yr = _file_year(rel_path)
        if active_year is not None and yr is not None and yr < active_year:
            if new_info["sha256"] != prev_info["sha256"]:
                errors.append(
                    f"Immutable historical partition {rel_path} changed SHA256 "
                    f"({prev_info['sha256'][:12]} -> {new_info['sha256'][:12]})"
                )
        if new_info["row_count"] < prev_info["row_count"]:
            errors.append(
                f"Partition {rel_path} shrunk row_count: {prev_info['row_count']} -> "
                f"{new_info['row_count']}"
            )
        prev_min = prev_info.get("min_ts_ms")
        new_min = new_info.get("min_ts_ms")
        if prev_min is not None and (new_min is None or new_min > prev_min):
            errors.append(f"Partition {rel_path} lost early min_ts_ms: {prev_min} -> {new_min}")

        prev_max = prev_info.get("max_ts_ms")
        new_max = new_info.get("max_ts_ms")
        if prev_max is not None and (new_max is None or new_max < prev_max):
            errors.append(f"Partition {rel_path} regressed max_ts_ms: {prev_max} -> {new_max}")

        for col_name, prev_cnt in prev_info.get("observed_counts", {}).items():
            new_cnt = new_info.get("observed_counts", {}).get(col_name, 0)
            if new_cnt < prev_cnt:
                errors.append(
                    f"Partition {rel_path} shrunk observed count for {col_name}: "
                    f"{prev_cnt} -> {new_cnt}"
                )

    return errors
