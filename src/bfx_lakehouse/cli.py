"""CLI entrypoints for discovery, backfill workers, orchestrator, lakehouse build, and sync."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
import threading
import time
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pyarrow as pa
import pyarrow.compute as pc

from bfx_lakehouse.catalog import (
    FUNDING_AGGREGATIONS,
    FUNDING_CURRENCIES,
    HEARTBEAT_CANDLE_SYMBOLS,
    HEARTBEAT_STATS1_KEYS,
    PAIR_CREDITS_COMBINATIONS,
    START_2021_MS,
    TARGET_PAIR_SYMBOLS,
    TRADING_PAIRS,
    symbol_to_slug,
)
from bfx_lakehouse.checkpoint import (
    CheckpointPoller,
    clear_partial_chunk_files,
    download_manifested_checkpoints,
    download_partial_chunk_asset,
    download_release_asset_matches,
    ensure_checkpoint_release,
    ensure_named_release,
    github_quota_pause_seconds,
    read_completed_chunk_metadata,
    read_partial_chunk_state,
    read_raw_chunk_parquet,
    sha256_file,
    upload_checkpoint_files,
    validate_complete_receipt,
    write_partial_chunk_parquet,
    write_raw_chunk_parquet,
)
from bfx_lakehouse.chunks import (
    ChunkSpec,
    build_chunk_manifest,
    build_kaggle_batch,
    make_chunk_id,
    select_next_chunk,
)
from bfx_lakehouse.cleaner import (
    clean_candles_1m,
    clean_funding_metrics_1m,
    clean_funding_stats_1h,
    clean_liquidations,
    clean_pair_credits_1m,
    clean_positions_1m,
)
from bfx_lakehouse.discovery import (
    DAY_MS,
    SeriesDiscovery,
    discover_all_series_starts,
    endpoint_path_for_series,
    fetch_futures_symbol_set,
)
from bfx_lakehouse.heartbeat import MINUTE_MS, build_exchange_heartbeat, covered_minutes_from_chunks
from bfx_lakehouse.http_client import BitfinexClient, BucketRateLimitedError, RotateIPSignal
from bfx_lakehouse.kaggle_backfill_checkpoints import (
    GITHUB_CHECKPOINT_SLOTS,
    KaggleBackfillCheckpoints,
    save_worker_batch,
    worker_checkpoint_store,
)
from bfx_lakehouse.kaggle_checkpoint_store import KaggleCheckpointStore
from bfx_lakehouse.kaggle_ops import (
    DEFAULT_DATASET_OWNER,
    DEFAULT_DATASET_SLUG,
    KaggleCommandError,
    _command_http_status,
    build_kaggle_kernel_bundle,
    download_dataset_files,
    download_kernel_output,
    get_kernel_status,
    get_latest_kernel_run,
    push_kernel_versioned,
    validate_kaggle_metadata,
    write_dataset_metadata,
)
from bfx_lakehouse.manifest import build_dataset_manifest, validate_zero_loss_upgrade
from bfx_lakehouse.pagination import (
    WorkerDeadlineReached,
    fetch_forward_candles_or_stats,
    fetch_funding_stats_reverse,
    fetch_liquidations_forward,
)
from bfx_lakehouse.publication import (
    PublicationJournal,
    current_dataset_version,
    publish_verified,
    reconcile_publication,
    recover_pending_publication,
    write_verified_state,
)
from bfx_lakehouse.sync_checkpoint import SyncCheckpoints
from bfx_lakehouse.vortex_io import (
    align_partition_schema,
    partition_table_by_year,
    read_vortex_table,
    write_vortex_compact,
)


def floor_completed_minute_ms(now_ms: int | None = None) -> int:
    """Return latest completed UTC minute boundary (at least 60s before now)."""
    cur = now_ms if now_ms is not None else int(time.time() * 1000)
    return ((cur // MINUTE_MS) - 1) * MINUTE_MS


def parse_utc_to_ms(value: str) -> int:
    """Parse ISO-8601 UTC string (or integer ms) into epoch milliseconds."""
    if value.isdigit():
        return int(value)
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return int(parsed.timestamp() * 1000)


def _completed_ids_from_assets(assets: set[str]) -> set[str]:
    """Return chunk IDs that have BOTH .meta.json and .parquet present in release assets."""
    return {
        name[:-10]
        for name in assets
        if name.endswith(".meta.json") and not name.endswith(".part.meta.json")
        and f"{name[:-10]}.parquet" in assets
    }


def _fetch_chunk_rows(
    client: BitfinexClient,
    chunk: ChunkSpec,
    resume_rows: list[list] | None = None,
    resume_cursor: int | None = None,
    resume_overflows: list[int] | None = None,
    on_progress: Callable[[list[list], int, list[int]], None] | None = None,
    deadline_monotonic: float | None = None,
) -> tuple[list[list], list[int]]:
    path = endpoint_path_for_series(chunk.endpoint_family, chunk.symbol, chunk.extra)
    acc_rows = list(resume_rows or [])
    acc_overflows = list(resume_overflows or [])

    if chunk.endpoint_family in {"candles", "stats1"}:
        eff_start = resume_cursor if resume_cursor is not None else chunk.start_ms
        new_rows = fetch_forward_candles_or_stats(
            client,
            chunk.bucket,
            path,
            eff_start,
            chunk.end_ms,
            on_page=(
                lambda batch, nxt: (
                    acc_rows.extend(batch),
                    on_progress(acc_rows, nxt, acc_overflows),
                )
            )
            if on_progress
            else None,
            deadline_monotonic=deadline_monotonic,
            clock=time.monotonic,
        )
        return (list(resume_rows or []) + new_rows if on_progress is None else acc_rows), []
    if chunk.endpoint_family == "funding_stats":
        eff_end = (resume_cursor + 1) if resume_cursor is not None else chunk.end_ms
        new_rows = fetch_funding_stats_reverse(
            client,
            path,
            chunk.start_ms,
            eff_end,
            on_page=(
                lambda batch, nxt: (
                    acc_rows.extend(batch),
                    on_progress(acc_rows, nxt, acc_overflows),
                )
            )
            if on_progress
            else None,
            deadline_monotonic=deadline_monotonic,
            clock=time.monotonic,
        )
        return (list(resume_rows or []) + new_rows if on_progress is None else acc_rows), []
    if chunk.endpoint_family == "liquidations":
        eff_start = resume_cursor if resume_cursor is not None else chunk.start_ms
        res = fetch_liquidations_forward(
            client,
            eff_start,
            chunk.end_ms,
            on_page=(
                lambda batch, nxt, ovf: (
                    acc_rows.extend(batch),
                    acc_overflows.extend(ovf),
                    on_progress(acc_rows, nxt, acc_overflows),
                )
            )
            if on_progress
            else None,
            deadline_monotonic=deadline_monotonic,
            clock=time.monotonic,
            resume_rows=resume_rows,
        )
        if on_progress is not None:
            return acc_rows, sorted(set(acc_overflows))
        return list(resume_rows or []) + res.rows, sorted(
            set(acc_overflows) | set(res.overflow_timestamps_ms)
        )
    raise ValueError(f"Unsupported endpoint_family: {chunk.endpoint_family}")


def _fetch_adjacent_liquidation_chunks(
    client: BitfinexClient, chunks: list[ChunkSpec], out_dir: Path,
    deadline: float, completed: list[str],
) -> None:
    """Share one forward cursor across adjacent windows and retain each frozen receipt."""
    ends = [chunk.end_ms for chunk in chunks]
    rows: list[list[list]] = [[] for chunk in chunks]
    overflows: list[set[int]] = [set() for chunk in chunks]
    first_pending = 0

    def save_page(batch: list[list], cursor: int, warnings: list[int]) -> None:
        nonlocal first_pending
        for row in batch:
            rows[bisect_right(ends, int(row[2]))].append(row)
        for timestamp in warnings:
            overflows[bisect_right(ends, timestamp)].add(timestamp)
        while first_pending < len(chunks) and ends[first_pending] <= cursor:
            chunk = chunks[first_pending]
            markers = sorted(overflows[first_pending])
            write_raw_chunk_parquet(
                chunk, rows[first_pending], out_dir,
                ms_overflow_warnings=len(markers), overflow_timestamps_ms=markers,
            )
            clear_partial_chunk_files(chunk.chunk_id, out_dir)
            completed.append(chunk.chunk_id)
            rows[first_pending].clear()
            first_pending += 1
        if first_pending < len(chunks) and cursor > chunks[first_pending].start_ms:
            write_partial_chunk_parquet(
                chunks[first_pending], rows[first_pending], cursor,
                sorted(overflows[first_pending]), out_dir,
            )

    result = fetch_liquidations_forward(
        client, chunks[0].start_ms, ends[-1], on_page=save_page,
        deadline_monotonic=deadline, clock=time.monotonic,
    )
    save_page([], result.cursor_ms, [])


def _run_worker_loop(
    chunks: list[ChunkSpec],
    out_dir: Path,
    release_repo: str | None = None,
    release_tag: str = "checkpoints-v1",
    max_minutes: float = 25.0,
    completed_ids: set[str] | None = None,
    leased_ids: set[str] | None = None,
    lock: threading.Lock | None = None,
    extra_leased_fn: Callable[[], set[str]] | None = None,
    coalesce_liquidations: bool = False,
) -> dict:
    """Fetch chunks dynamically, checkpointing each immediately and saving partials on cutoff."""
    done = completed_ids if completed_ids is not None else set()
    leased = leased_ids if leased_ids is not None else set()
    started = time.monotonic()
    deadline = started + max_minutes * 60.0
    local_completed: list[str] = []
    outcome = "done"
    adjacent = {
        chunk.start_ms: chunk for chunk in chunks if chunk.endpoint_family == "liquidations"
    } if coalesce_liquidations and lock is None and not release_repo else {}

    def _release_lease(cid: str) -> None:
        if lock:
            with lock:
                leased.discard(cid)
        else:
            leased.discard(cid)

    with BitfinexClient() as client:
        while time.monotonic() < deadline:
            blocked = {
                b
                for b in ("candles", "stats1", "funding_stats", "liquidations")
                if client.is_bucket_blocked(b)
            }
            if lock:
                with lock:
                    effective_leased = leased | (extra_leased_fn() if extra_leased_fn else set())
                    chunk = select_next_chunk(chunks, done, effective_leased, blocked)
                    if chunk is not None:
                        leased.add(chunk.chunk_id)
            else:
                effective_leased = leased | (extra_leased_fn() if extra_leased_fn else set())
                chunk = select_next_chunk(chunks, done, effective_leased, blocked)
                if chunk is not None:
                    leased.add(chunk.chunk_id)

            if chunk is None:
                remaining_any = any(
                    c.chunk_id not in done and c.chunk_id not in effective_leased for c in chunks
                )
                if remaining_any and blocked:
                    outcome = "rotate_ip"
                break

            if release_repo and read_partial_chunk_state(chunk.chunk_id, out_dir) is None:
                try:
                    download_partial_chunk_asset(release_repo, release_tag, chunk.chunk_id, out_dir)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[warn] Could not check partial asset for {chunk.chunk_id}: {exc}",
                        file=sys.stderr,
                    )

            partial = read_partial_chunk_state(chunk.chunk_id, out_dir)
            if adjacent and chunk.endpoint_family == "liquidations" and not partial:
                group = [chunk]
                while len(group) < 8:
                    following = adjacent.get(group[-1].end_ms)
                    if (
                        following is None or following.series_id != chunk.series_id
                        or following.chunk_id in done or following.chunk_id in effective_leased
                        or read_partial_chunk_state(following.chunk_id, out_dir) is not None
                    ):
                        break
                    group.append(following)
                if len(group) > 1:
                    finished: list[str] = []
                    try:
                        _fetch_adjacent_liquidation_chunks(
                            client, group, out_dir, deadline, finished,
                        )
                    except WorkerDeadlineReached:
                        outcome = "time_limit"
                        break
                    except BucketRateLimitedError:
                        client.mark_bucket_blocked(chunk.bucket)
                    except RotateIPSignal:
                        outcome = "rotate_ip"
                        break
                    finally:
                        done.update(finished)
                        local_completed.extend(finished)
                        _release_lease(chunk.chunk_id)
                    continue
            r_rows = partial[0] if partial else []
            default_cur = (
                (chunk.end_ms - 1) if chunk.endpoint_family == "funding_stats" else chunk.start_ms
            )
            r_cursor = partial[1] if partial else default_cur
            r_ovf = partial[2] if partial else []
            progress = {"rows": list(r_rows), "cursor": r_cursor, "overflows": list(r_ovf)}

            def _on_progress(
                rows_acc: list[list],
                nxt_cur: int,
                ovf_acc: list[int],
                _prog: dict = progress,
                chunk_obj: ChunkSpec = chunk,
            ) -> None:
                _prog["rows"] = rows_acc
                _prog["cursor"] = nxt_cur
                _prog["overflows"] = ovf_acc
                write_partial_chunk_parquet(chunk_obj, rows_acc, nxt_cur, ovf_acc, out_dir)

            def _flush_partial(chunk_obj: ChunkSpec = chunk, prog: dict = progress) -> None:
                moved = (
                    int(prog["cursor"]) < (chunk_obj.end_ms - 1)
                    if chunk_obj.endpoint_family == "funding_stats"
                    else int(prog["cursor"]) > chunk_obj.start_ms
                )
                if prog["rows"] or moved:
                    part_pq, part_meta = write_partial_chunk_parquet(
                        chunk_obj,
                        prog["rows"],
                        int(prog["cursor"]),
                        list(prog["overflows"]),
                        out_dir,
                    )
                    if release_repo:
                        upload_checkpoint_files(
                            release_repo,
                            release_tag,
                            [part_pq, part_meta],
                            chunk_id=chunk_obj.chunk_id,
                            clobber=True,
                        )

            try:
                rows, overflow_ts = _fetch_chunk_rows(
                    client,
                    chunk,
                    resume_rows=r_rows,
                    resume_cursor=partial[1] if partial else None,
                    resume_overflows=r_ovf,
                    on_progress=_on_progress,
                    deadline_monotonic=deadline,
                )
                pq_path, meta_path = write_raw_chunk_parquet(
                    chunk,
                    rows,
                    out_dir,
                    ms_overflow_warnings=len(overflow_ts),
                    overflow_timestamps_ms=overflow_ts,
                )
                if release_repo:
                    upload_checkpoint_files(
                        release_repo,
                        release_tag,
                        [pq_path, meta_path],
                        chunk_id=chunk.chunk_id,
                        clobber=False,
                    )
                clear_partial_chunk_files(chunk.chunk_id, out_dir)
                if lock:
                    with lock:
                        done.add(chunk.chunk_id)
                        leased.discard(chunk.chunk_id)
                else:
                    done.add(chunk.chunk_id)
                    leased.discard(chunk.chunk_id)
                local_completed.append(chunk.chunk_id)
            except WorkerDeadlineReached:
                _flush_partial()
                _release_lease(chunk.chunk_id)
                outcome = "time_limit"
                break
            except BucketRateLimitedError:
                _flush_partial()
                client.mark_bucket_blocked(chunk.bucket)
                _release_lease(chunk.chunk_id)
            except RotateIPSignal:
                _flush_partial()
                _release_lease(chunk.chunk_id)
                outcome = "rotate_ip"
                break
            except Exception:
                _flush_partial()
                _release_lease(chunk.chunk_id)
                raise
        else:
            outcome = "time_limit"

    return {"outcome": outcome, "completed": local_completed}


def cmd_discover(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    end_ms = parse_utc_to_ms(args.end_utc) if args.end_utc else (
        floor_completed_minute_ms() + MINUTE_MS
    )
    with BitfinexClient() as client:
        discoveries = discover_all_series_starts(
            client, start_floor_ms=parse_utc_to_ms(args.start_utc), end_ms=end_ms
        )
        futures = sorted(fetch_futures_symbol_set(client))
    (out_dir / "discovery.json").write_text(
        json.dumps({k: v.to_dict() for k, v in discoveries.items()}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "futures_symbols.json").write_text(json.dumps(futures, indent=2), encoding="utf-8")


def cmd_plan_backfill(args: argparse.Namespace) -> None:
    raw = json.loads(Path(args.discovery).read_text(encoding="utf-8"))
    discoveries = {k: SeriesDiscovery.from_dict(v) for k, v in raw.items()}
    end_ms = parse_utc_to_ms(args.end_utc) if args.end_utc else (
        floor_completed_minute_ms() + MINUTE_MS
    )
    requested_start = parse_utc_to_ms(args.start_utc) if args.start_utc else None
    if requested_start is not None:
        if requested_start >= end_ms:
            raise ValueError("Backfill start must precede the collection cutoff")
        discoveries = {
            sid: replace(disc, earliest_ms=max(requested_start, disc.earliest_ms))
            if disc.earliest_ms is not None else disc
            for sid, disc in discoveries.items()
        }
    chunks = build_chunk_manifest(discoveries, end_ms=end_ms)
    payload = {
        "start_ms": requested_start if requested_start is not None else _backfill_start(chunks),
        "end_ms": end_ms,
        "chunk_count": len(chunks),
        "chunks": [c.to_dict() for c in chunks],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _backfill_start(chunks: list[ChunkSpec]) -> int:
    return min((chunk.start_ms for chunk in chunks), default=START_2021_MS)


def _validate_frozen_backfill_scope(
    scope: dict, requested_start: int, requested_end: int | None,
) -> tuple[int, int]:
    start_ms = int(scope["start_ms"])
    end_ms = int(scope["end_ms"])
    if start_ms != requested_start or (requested_end is not None and end_ms != requested_end):
        raise ValueError(
            f"Requested dates conflict with the frozen backfill scope [{start_ms}, {end_ms})"
        )
    if start_ms >= end_ms:
        raise ValueError("Backfill start must precede the collection cutoff")
    return start_ms, end_ms


def cmd_prepare_backfill(args: argparse.Namespace) -> None:
    """Freeze the backfill window before discovery and resume matching requests."""
    start = parse_utc_to_ms(args.start_utc)
    requested_end = parse_utc_to_ms(args.end_utc) if args.end_utc else None
    if requested_end is not None and requested_end <= start:
        raise ValueError("Backfill start must precede the collection cutoff")
    repo, tag = args.repo, args.release_tag
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    scope_file = work_dir / "backfill_scope.json"
    manifest_file = work_dir / "tasks_manifest.json"
    discovery_file = work_dir / "discovery.json"
    futures_file = work_dir / "futures_symbols.json"
    names = (scope_file, manifest_file, discovery_file, futures_file)
    dataset = getattr(args, "checkpoint_dataset", None)
    store = KaggleCheckpointStore(dataset) if dataset else None
    if store:
        store.restore(work_dir, names={path.name for path in names})
    else:
        ensure_named_release(repo, tag, "Backfill checkpoints")
        for path in names:
            download_release_asset_matches(repo, tag, work_dir, path.name)

    if scope_file.exists():
        scope = json.loads(scope_file.read_text(encoding="utf-8"))
    elif manifest_file.exists():
        plan = json.loads(manifest_file.read_text(encoding="utf-8"))
        scope = {
            "start_ms": plan.get("start_ms", _backfill_start(
                [ChunkSpec.from_dict(chunk) for chunk in plan["chunks"]]
            )),
            "end_ms": plan["end_ms"],
        }
    else:
        if discovery_file.exists() or futures_file.exists():
            raise ValueError(
                "Cannot validate legacy discovery assets without a frozen backfill scope"
            )
        scope = {
            "start_ms": start,
            "end_ms": requested_end if requested_end is not None else (
                floor_completed_minute_ms() + MINUTE_MS
            ),
        }
    start_ms, end_ms = _validate_frozen_backfill_scope(scope, start, requested_end)
    if not scope_file.exists():
        scope_file.write_text(json.dumps(scope, indent=2), encoding="utf-8")
        if store:
            store.put({scope_file.name: scope_file})
        else:
            upload_checkpoint_files(repo, tag, [scope_file])

    if manifest_file.exists():
        plan = json.loads(manifest_file.read_text(encoding="utf-8"))
        plan.setdefault("start_ms", start_ms)
        _validate_frozen_backfill_scope(plan, start_ms, end_ms)
        if not discovery_file.is_file() or not futures_file.is_file():
            raise RuntimeError("Frozen tasks manifest is missing its discovery assets")
        return

    if not discovery_file.is_file() or not futures_file.is_file():
        discovery_dir = work_dir / "discover"
        cmd_discover(argparse.Namespace(
            out_dir=str(discovery_dir), start_utc=str(start_ms), end_utc=str(end_ms),
        ))
        for path in (discovery_file, futures_file):
            if not path.exists():
                (discovery_dir / path.name).replace(path)
                if store is None:
                    upload_checkpoint_files(repo, tag, [path])
    cmd_plan_backfill(argparse.Namespace(
        discovery=str(discovery_file), start_utc=str(start_ms), end_utc=str(end_ms),
        out=str(manifest_file),
    ))
    if store:
        store.put({path.name: path for path in (manifest_file, discovery_file, futures_file)})
    else:
        upload_checkpoint_files(repo, tag, [manifest_file])


def cmd_run_worker(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    dataset = getattr(args, "checkpoint_dataset", None)
    if dataset:
        if args.release_repo or not args.checkpoint_slot or not args.chunk_ids:
            raise ValueError("Kaggle workers require a checkpoint slot and assigned chunks")
        plan = KaggleCheckpointStore(dataset)
        restored = plan.restore(
            manifest_path.parent, names={manifest_path.name},
            pinned_version=getattr(args, "checkpoint_plan_version", None),
        )
        if manifest_path.name not in restored:
            raise RuntimeError("Tasks manifest is missing from Kaggle")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_chunks = [ChunkSpec.from_dict(c) for c in manifest["chunks"]]
    if args.chunk_ids:
        wanted = {x.strip() for x in args.chunk_ids.split(",") if x.strip()}
        unknown = wanted - {c.chunk_id for c in all_chunks}
        if unknown:
            raise ValueError(
                f"Requested chunks are missing from the tasks manifest: {sorted(unknown)}"
            )
        chunks = [c for c in all_chunks if c.chunk_id in wanted]
    else:
        chunks = all_chunks

    completed_ids: set[str] = set()
    worker_store = worker_checkpoint_store(dataset, args.checkpoint_slot) if dataset else None
    if worker_store:
        worker_store.refresh()
        for chunk in chunks:
            receipt = worker_store.receipts.get(f"{chunk.chunk_id}.meta.json")
            payload = worker_store.files.get(f"{chunk.chunk_id}.parquet")
            if receipt and payload:
                meta = validate_complete_receipt(json.loads(receipt), chunk)
                if meta["sha256"] != payload[1]:
                    raise ValueError(f"Conflicting Kaggle checkpoint for {chunk.chunk_id}")
                completed_ids.add(chunk.chunk_id)
        remaining = {chunk.chunk_id for chunk in chunks} - completed_ids
        partial_names = {
            f"{cid}{suffix}" for cid in remaining for suffix in (".part.parquet", ".part.meta.json")
        }
        if worker_store.version and partial_names:
            worker_store.restore(
                out_dir, names=partial_names, pinned_version=worker_store.version,
            )
        resume = getattr(args, "resume_kaggle_partials", None)
        if resume:
            KaggleCheckpointStore(f"{dataset}-notebooks").restore(
                out_dir, names={
                    f"{cid}{suffix}"
                    for cid in remaining & set(resume.split(","))
                    if not (out_dir / f"{cid}.part.meta.json").exists()
                    for suffix in (".part.parquet", ".part.meta.json")
                },
            )
    elif args.release_repo:
        poller = CheckpointPoller(
            args.release_repo,
            args.release_tag,
            target_chunk_ids=[c.chunk_id for c in chunks],
        )
        completed_ids = poller.verified_completed(chunks, Path(args.out_dir) / "receipts")

    try:
        res = _run_worker_loop(
            chunks=chunks, out_dir=out_dir,
            release_repo=args.release_repo, release_tag=args.release_tag,
            max_minutes=args.max_minutes, completed_ids=completed_ids,
            coalesce_liquidations=worker_store is not None,
        )
    finally:
        if worker_store:
            save_worker_batch(worker_store, out_dir, chunks)
    (out_dir / "worker_result.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )


WORKER_DISPATCH_GRACE_SECONDS = 180
KAGGLE_BACKED_DISPATCH_PER_POLL = 6
KAGGLE_FAILED_STATES = {
    "error", "failed", "cancelled", "canceled", "cancel_acknowledged", "timed_out",
}
KAGGLE_TERMINAL_STATES = {"complete", "completed"} | KAGGLE_FAILED_STATES


def _list_gh_worker_runs(repo: str) -> list[dict]:
    proc = subprocess.run(
        [
            "gh",
            "run",
            "list",
            "-R",
            repo,
            "--workflow",
            "backfill-worker.yml",
            "--json",
            "databaseId,displayTitle,status",
            "-L",
            "100",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def _get_gh_worker_status(repo: str, run_id: int) -> str:
    proc = subprocess.run(
        ["gh", "run", "view", str(run_id), "-R", repo, "--json", "status"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)["status"]


def _reconcile_github_leases(
    repo: str, leases: dict[str, dict], runs: list[dict], now: float,
) -> None:
    by_title = {run["displayTitle"]: run for run in runs}
    by_id = {run["databaseId"]: run for run in runs}
    for lease_id, lease in list(leases.items()):
        provider_id = lease.get("run_id")
        run = by_id.get(provider_id) if provider_id else by_title.get(f"Backfill {lease_id}")
        if run is not None:
            lease["run_id"] = run["databaseId"]
            status = run["status"]
        elif provider_id is not None:
            status = _get_gh_worker_status(repo, provider_id)
        elif now - lease["reserved_at"] >= WORKER_DISPATCH_GRACE_SECONDS:
            # Dispatch never supplied an ID and no run matches the persisted correlation key.
            del leases[lease_id]
            continue
        else:
            continue
        if status == "completed":
            del leases[lease_id]


def _dispatch_gh_worker(
    repo: str, chunk_ids: list[str], release_tag: str, lease_id: str,
    *, checkpoint_dataset: str | None = None, checkpoint_slot: int | None = None,
    checkpoint_plan_version: int | None = None,
    resume_kaggle_partials: set[str] | None = None,
) -> int | None:
    payload = {
        "ref": "main",
        "inputs": {
            "chunk_ids": ",".join(chunk_ids), "release_tag": release_tag, "lease_id": lease_id,
        },
    }
    if checkpoint_dataset:
        del payload["inputs"]["release_tag"]
        payload["inputs"].update(
            checkpoint_dataset=checkpoint_dataset, checkpoint_slot=str(checkpoint_slot),
            checkpoint_plan_version=str(checkpoint_plan_version),
            resume_kaggle_partials=",".join(sorted(resume_kaggle_partials or set())),
        )
    proc = subprocess.run(
        [
            "gh",
            "api", "-X", "POST",
            "-H", "X-GitHub-Api-Version: 2026-03-10",
            f"repos/{repo}/actions/workflows/backfill-worker.yml/dispatches",
            "--input", "-",
        ],
        input=json.dumps(payload),
        check=True,
        capture_output=True,
        text=True,
    )
    if not proc.stdout.strip():
        return None
    return int(json.loads(proc.stdout)["workflow_run_id"])


def _poll_kaggle_lease(kref: str, lease: dict, now: float) -> tuple[str, str | None]:
    version = lease.get("version")
    if version is None:
        latest = get_latest_kernel_run(kref)
        attempt = lease.get("attempt_id")
        expected = f"ATTEMPT_ID = {attempt!r}"
        if latest is not None and (not attempt or expected in latest.source.splitlines()):
            lease["version"] = latest.version
            lease["status"] = "running"
            status = latest.status
        elif latest is not None and latest.status not in KAGGLE_TERMINAL_STATES:
            return "wait", None
        elif now - lease.get("reserved_at", 0) >= WORKER_DISPATCH_GRACE_SECONDS:
            return "release", None
        else:
            return "wait", None
    else:
        status = lease.get("run_status") or get_kernel_status(f"{kref}/{version}")
    if status in KAGGLE_TERMINAL_STATES:
        lease["run_status"] = status
        return "harvest", status
    return "wait", status


def _harvest_kaggle_slot(
    repo: str,
    release_tag: str,
    kaggle_owner: str,
    slot: int,
    work_dir: Path,
    completed_ids: set[str],
    lock: threading.Lock,
    expected_ids: set[str] | None = None,
    version: int | None = None,
    resume_on_github: set[str] | None = None,
    attempt_id: str | None = None,
    expected_chunks: dict[str, ChunkSpec] | None = None,
    checkpoint_store: KaggleCheckpointStore | None = None,
) -> bool:
    """Download completed & partial chunks from a finished Kaggle run and persist checkpoints."""
    kref = f"{kaggle_owner}/bfx-vortex-worker-{slot}"
    k_out = work_dir / f"kaggle_out_{slot}"
    k_out.mkdir(parents=True, exist_ok=True)
    try:
        for f in k_out.glob("*"):
            f.unlink()
        download_kernel_output(kref, k_out, version=version)
        metas = read_completed_chunk_metadata(k_out)
        uploaded_cids: list[str] = []
        batch: dict[str, Path] = {}
        summary_path = k_out / "worker_summary.json"
        if not summary_path.is_file():
            raise RuntimeError("Kaggle output is missing the worker summary")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if attempt_id is not None and summary.get("attempt_id") != attempt_id:
            raise RuntimeError("Kaggle output does not match the reserved worker attempt")
        if not set(summary["completed"]).issubset(metas):
            raise RuntimeError("Kaggle worker completed chunks missing from its output")
        for cid, meta in metas.items():
            if expected_ids is not None and cid not in expected_ids:
                continue
            if expected_chunks is not None and any(
                meta.get(key) != value
                for key, value in expected_chunks[cid].to_dict().items() if key != "priority"
            ):
                raise RuntimeError(f"Kaggle checkpoint scope disagrees with the manifest: {cid}")
            pq_f = k_out / f"{cid}.parquet"
            meta_f = k_out / f"{cid}.meta.json"
            if not pq_f.is_file() or sha256_file(pq_f) != meta["sha256"]:
                raise RuntimeError(f"Kaggle checkpoint payload failed verification for {cid}")
            if checkpoint_store:
                batch.update({pq_f.name: pq_f, meta_f.name: meta_f})
            else:
                upload_checkpoint_files(repo, release_tag, [pq_f, meta_f], chunk_id=cid)
            uploaded_cids.append(cid)
        # Also rescue any mid-chunk .part.* progress written before 429 or deadline
        for part_meta in sorted(k_out.glob("*.part.meta.json")):
            cid = part_meta.name[: -len(".part.meta.json")]
            if cid in metas or (expected_ids is not None and cid not in expected_ids):
                continue
            part_pq = k_out / f"{cid}.part.parquet"
            pmeta = json.loads(part_meta.read_text(encoding="utf-8"))
            if not part_pq.is_file() or sha256_file(part_pq) != pmeta.get("sha256"):
                raise RuntimeError(f"Kaggle partial checkpoint failed verification for {cid}")
            if checkpoint_store:
                batch.update({part_pq.name: part_pq, part_meta.name: part_meta})
            else:
                upload_checkpoint_files(
                    repo, release_tag, [part_pq, part_meta], chunk_id=cid, clobber=True
                )
            if resume_on_github is not None:
                resume_on_github.add(cid)
        if checkpoint_store and batch:
            checkpoint_store.put(batch)
        if uploaded_cids:
            with lock:
                completed_ids.update(uploaded_cids)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Failed harvesting Kaggle slot {slot}: {exc}", file=sys.stderr)
        return False


def _load_worker_state(
    repo: str, release_tag: str, path: Path, store: KaggleCheckpointStore | None = None,
) -> dict:
    if store:
        store.restore(path.parent, names={path.name})
    else:
        download_release_asset_matches(repo, release_tag, path.parent, pattern=path.name)
    if not path.is_file():
        backup = path.with_name(f"{path.stem}_prev.json")
        if store:
            store.restore(path.parent, names={backup.name})
        else:
            download_release_asset_matches(repo, release_tag, path.parent, pattern=backup.name)
        if backup.is_file():
            path.write_bytes(backup.read_bytes())
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _persist_worker_state(
    repo: str, release_tag: str, path: Path, workers: dict[int | str, dict],
    store: KaggleCheckpointStore | None = None,
) -> None:
    """Publish the previous snapshot before atomically replacing the current snapshot."""
    previous = path.read_text(encoding="utf-8") if path.exists() else None
    payload = json.dumps({str(k): v for k, v in workers.items()}, indent=2)
    if previous == payload:
        return
    with TemporaryDirectory(prefix="lease-", dir=path.parent) as temp:
        directory = Path(temp)
        batch = {}
        if previous is not None:
            backup = directory / f"{path.stem}_prev.json"
            backup.write_text(previous, encoding="utf-8")
            if store:
                batch[backup.name] = backup
            else:
                upload_checkpoint_files(repo, release_tag, [backup], clobber=True)
        current = directory / path.name
        current.write_text(payload, encoding="utf-8")
        if store:
            store.put(batch | {current.name: current})
        else:
            upload_checkpoint_files(repo, release_tag, [current], clobber=True)
        current.replace(path)


def _persist_backfill_state(persist: Callable[[], None], deadline: float) -> bool:
    """Keep reservations in memory while Kaggle temporarily limits control writes."""
    while True:
        try:
            persist()
            return True
        except KaggleCommandError as exc:
            if _command_http_status(exc) != 429:
                raise
            delay = min(60, deadline - time.monotonic())
            if delay <= 0:
                return False
            print(
                f"[warn] Kaggle is limiting lease updates. Retrying in {delay:.0f}s.",
                file=sys.stderr, flush=True,
            )
            time.sleep(delay)
            if time.monotonic() >= deadline:
                return False


def cmd_orchestrate_backfill(args: argparse.Namespace) -> None:
    validate_kaggle_metadata(owner=args.kaggle_owner)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks = [ChunkSpec.from_dict(c) for c in manifest["chunks"]]
    expected_chunks = {c.chunk_id: c for c in chunks}
    expected_ids = set(expected_chunks)
    if not expected_ids or len(expected_ids) != len(chunks):
        raise ValueError("Tasks manifest must contain unique checkpoint chunks")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    dataset = getattr(args, "checkpoint_dataset", None)
    kaggle_backfill = KaggleBackfillCheckpoints(dataset, args.max_gh_workers) if dataset else None
    control = kaggle_backfill.control if kaggle_backfill else None
    plan_version = None
    if kaggle_backfill:
        plan = KaggleCheckpointStore(dataset)
        plan.refresh()
        manifest_entry = plan.files.get(manifest_path.name)
        if manifest_entry is None or manifest_entry[1] != sha256_file(manifest_path):
            raise ValueError("The local tasks manifest differs from the frozen Kaggle plan")
        plan_version = plan.version
        assets = kaggle_backfill.poll()
        completed_ids = kaggle_backfill.verified_completed(chunks)
    else:
        ensure_checkpoint_release(args.repo, args.release_tag)
        upload_checkpoint_files(args.repo, args.release_tag, [manifest_path])
        poller = CheckpointPoller(
            args.repo, args.release_tag, target_chunk_ids=expected_ids, tags_per_poll=4
        )
        assets = poller.poll()
        completed_ids = poller.verified_completed(chunks, work_dir / "receipts", assets=assets)
    resumed_by_github = {
        name.removesuffix(".part.meta.json") for name in assets if name.endswith(".part.meta.json")
    }

    leases: dict[str, list[str]] = {}
    lock = threading.Lock()
    started = time.monotonic()
    deadline = started + args.max_runtime_minutes * 60.0

    # Recover any Kaggle slots left active from a prior orchestrator cycle before pushing new runs
    kaggle_active: dict[int, dict] = {}
    slots_state_file = work_dir / "kaggle_slots_state.json"
    github_state_file = work_dir / "github_worker_state.json"
    try:
        saved = _load_worker_state(args.repo, args.release_tag, slots_state_file, control)
        github_active = _load_worker_state(
            args.repo, args.release_tag, github_state_file, control,
        )
        for slot_str, entry in saved.items():
            slot_num = int(slot_str)
            info = ({"chunks": entry, "version": None, "status": "running"}
                    if isinstance(entry, list) else entry)
            kaggle_active[slot_num] = info
            leases[f"kaggle_{slot_num}"] = info["chunks"]
        for lease_id, info in github_active.items():
            leases[f"gh_{lease_id}"] = info["chunks"]
    except Exception as exc:
        raise RuntimeError("Could not load saved worker leases safely") from exc

    def _persist_kaggle(until: float) -> bool:
        return _persist_backfill_state(
            lambda: _persist_worker_state(
                args.repo, args.release_tag, slots_state_file, kaggle_active, control,
            ),
            until,
        )

    def _persist_github() -> bool:
        return _persist_backfill_state(
            lambda: _persist_worker_state(
                args.repo, args.release_tag, github_state_file, github_active, control,
            ),
            deadline,
        )

    def _service_kaggle_slot(slot: int, persist_until: float) -> None:
        kref = f"{args.kaggle_owner}/bfx-vortex-worker-{slot}"
        info = kaggle_active[slot]
        before = dict(info)
        try:
            action, status = _poll_kaggle_lease(kref, info, time.time())
        except Exception as exc:
            print(f"[warn] Kaggle status check failed for slot {slot}: {exc}", file=sys.stderr)
            return
        if action == "harvest":
            harvested = _harvest_kaggle_slot(
                args.repo, args.release_tag, args.kaggle_owner, slot, work_dir,
                completed_ids, lock,
                expected_ids=set(info["chunks"]) & expected_ids,
                version=info["version"],
                resume_on_github=resumed_by_github,
                attempt_id=info.get("attempt_id"),
                expected_chunks=expected_chunks,
                checkpoint_store=kaggle_backfill.kaggle if kaggle_backfill else None,
            )
            if harvested:
                action = "release"
            else:
                info["status"] = "harvest_pending"
                if status in KAGGLE_FAILED_STATES:
                    info["harvest_failures"] = 1 + int(info.get("harvest_failures", 0))
                    if info["harvest_failures"] >= 3:
                        action = "release"
                        print(
                            f"[warn] Requeueing unharvested chunks from Kaggle {kref}/"
                            f"{info['version']} after terminal status {status}",
                            file=sys.stderr,
                        )
        if action == "release":
            with lock:
                leases.pop(f"kaggle_{slot}", None)
            del kaggle_active[slot]
            _persist_kaggle(persist_until)
        elif info != before:
            _persist_kaggle(persist_until)

    # Local 20th GH runner worker thread running alongside 19 dispatched GH worker runners
    local_leased: set[str] = set()

    def _remote_leases_snapshot() -> set[str]:
        return {cid for cids in leases.values() for cid in cids}

    def _local_runner() -> None:
        while time.monotonic() < deadline - 120:
            with lock:
                leased_flat = _remote_leases_snapshot() | local_leased
                pending_any = any(
                    c.chunk_id not in completed_ids and c.chunk_id not in leased_flat
                    for c in chunks
                )
                all_done = expected_ids.issubset(completed_ids)
            if all_done:
                break
            if not pending_any:
                time.sleep(5)
                continue
            worker_dir = work_dir / "local_worker"
            max_minutes = min(20.0, max(1.0, (deadline - time.monotonic()) / 60.0 - 2.0))
            if kaggle_backfill:
                with lock:
                    batch = build_kaggle_batch(
                        chunks, completed_ids, _remote_leases_snapshot() | local_leased,
                        max_minutes,
                    )
                    batch_ids = {chunk.chunk_id for chunk in batch}
                    local_leased.update(batch_ids)
                if not batch:
                    continue
                try:
                    kaggle_backfill.local.restore(worker_dir, names={
                        f"{cid}{suffix}" for cid in batch_ids
                        for suffix in (".part.parquet", ".part.meta.json")
                    })
                    try:
                        res = _run_worker_loop(
                            batch, worker_dir, max_minutes=max_minutes, coalesce_liquidations=True,
                        )
                    finally:
                        save_worker_batch(kaggle_backfill.local, worker_dir, batch)
                    with lock:
                        completed_ids.update(res["completed"])
                finally:
                    with lock:
                        local_leased.difference_update(batch_ids)
            else:
                res = _run_worker_loop(
                    chunks=chunks, out_dir=worker_dir, release_repo=args.repo,
                    release_tag=args.release_tag, max_minutes=max_minutes,
                    completed_ids=completed_ids, leased_ids=local_leased, lock=lock,
                    extra_leased_fn=_remote_leases_snapshot,
                )
            if res.get("outcome") == "rotate_ip":
                break

    local_thread = threading.Thread(target=_local_runner, daemon=True)
    local_thread.start()

    base_poll_sleep = float(getattr(args, "poll_seconds", 60.0))
    poll_sleep = base_poll_sleep

    while time.monotonic() < deadline:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pause = github_quota_pause_seconds()
            if pause:
                wait = min(pause, max(0, deadline - time.monotonic()))
                print(f"[warn] Pausing new assignments for GitHub API quota ({wait:.0f}s)",
                      file=sys.stderr)
                time.sleep(wait)
                continue
        try:
            if kaggle_backfill:
                assets = kaggle_backfill.poll()
                remote_done = kaggle_backfill.verified_completed(chunks)
            else:
                assets = poller.poll()
                remote_done = poller.verified_completed(
                    chunks, work_dir / "receipts", assets=assets,
                )
            poll_sleep = base_poll_sleep
            with lock:
                completed_ids.update(remote_done)
            resumed_by_github.update(
                name.removesuffix(".part.meta.json")
                for name in assets if name.endswith(".part.meta.json")
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[warn] Checkpoint polling failed (keeping prior completed set): {exc}",
                file=sys.stderr,
            )
            poll_sleep = min(180.0, poll_sleep * 1.5)
            time.sleep(poll_sleep)
            continue

        with lock:
            if expected_ids.issubset(completed_ids):
                break

        # Fill GH worker slots (up to max_gh_workers = 19)
        if args.max_gh_workers > 0 or github_active:
            try:
                runs = _list_gh_worker_runs(args.repo)
                before = set(github_active)
                updated = {lease_id: dict(info) for lease_id, info in github_active.items()}
                _reconcile_github_leases(args.repo, updated, runs, time.time())
                finished = before - updated.keys()
                if kaggle_backfill and finished:
                    new_assets = kaggle_backfill.reconcile_finished_slots({
                        github_active[lease_id]["slot"] for lease_id in finished
                    })
                    done = kaggle_backfill.verified_completed(chunks)
                    with lock:
                        completed_ids.update(done)
                    resumed_by_github.update(
                        name.removesuffix(".part.meta.json")
                        for name in new_assets if name.endswith(".part.meta.json")
                    )
                _persist_worker_state(
                    args.repo, args.release_tag, github_state_file, updated, control,
                )
                github_active.clear()
                github_active.update(updated)
                with lock:
                    for lease_id in before - github_active.keys():
                        leases.pop(f"gh_{lease_id}", None)
            except Exception as exc:
                print(f"[warn] Could not reconcile GitHub worker leases: {exc}", file=sys.stderr)
            else:
                live_ids = {
                    run["databaseId"] for run in runs if run["status"] != "completed"
                }
                live_ids.update(
                    entry["run_id"] for entry in github_active.values() if entry.get("run_id")
                )
                waiting = sum(entry.get("run_id") is None for entry in github_active.values())
                needed_gh = max(0, args.max_gh_workers - len(live_ids) - waiting)
                if kaggle_backfill:
                    needed_gh = min(needed_gh, KAGGLE_BACKED_DISPATCH_PER_POLL)
                assignments = []
                occupied = {entry.get("slot") for entry in github_active.values()}
                available = [
                    slot for slot in range(1, args.max_gh_workers + 1) if slot not in occupied
                ]
                for slot in available[:needed_gh]:
                    with lock:
                        leased_flat = _remote_leases_snapshot() | local_leased
                        batch = build_kaggle_batch(chunks, completed_ids, leased_flat, 20.0)
                        if not batch:
                            break
                        b_ids = [c.chunk_id for c in batch]
                        lease_id = uuid4().hex
                        leases[f"gh_{lease_id}"] = b_ids
                    github_active[lease_id] = {
                        "chunks": b_ids, "run_id": None, "reserved_at": time.time(), "slot": slot,
                    }
                    assignments.append((lease_id, b_ids, slot))
                if assignments and not _persist_github():
                    break
                for index, (lease_id, b_ids, slot) in enumerate(assignments):
                    if kaggle_backfill and index:
                        time.sleep(5)
                    try:
                        run_id = _dispatch_gh_worker(
                            args.repo, b_ids, args.release_tag, lease_id,
                            checkpoint_dataset=dataset, checkpoint_slot=slot,
                            checkpoint_plan_version=plan_version,
                            resume_kaggle_partials=set(b_ids) & resumed_by_github,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[warn] GitHub worker dispatch unconfirmed: {exc}", file=sys.stderr)
                        break
                    if run_id is not None:
                        github_active[lease_id]["run_id"] = run_id
                if assignments and control is None:
                    _persist_github()

        # Start GitHub runners before harvesting completed notebook outputs.
        for slot in sorted(kaggle_active):
            _service_kaggle_slot(slot, deadline)
        if args.enable_kaggle and time.monotonic() < deadline:
            launches = []
            for slot in range(1, args.kaggle_slots + 1):
                if slot in kaggle_active:
                    continue

                with lock:
                    leased_flat = _remote_leases_snapshot() | local_leased
                    batch = build_kaggle_batch(
                        chunks, completed_ids, leased_flat | resumed_by_github, 18.0
                    )
                    if batch:
                        batch_ids = [c.chunk_id for c in batch]
                        leases[f"kaggle_{slot}"] = batch_ids
                if batch:
                    attempt_id = uuid4().hex
                    try:
                        bundle = build_kaggle_kernel_bundle(
                            slot, batch, work_dir, owner=args.kaggle_owner, attempt_id=attempt_id,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[warn] Kaggle bundle failed for slot {slot}: {exc}", file=sys.stderr
                        )
                        with lock:
                            leases.pop(f"kaggle_{slot}", None)
                        continue
                    kaggle_active[slot] = {
                        "chunks": batch_ids,
                        "version": None,
                        "status": "dispatching",
                        "attempt_id": attempt_id,
                        "reserved_at": time.time(),
                        "harvest_failures": 0,
                    }
                    launches.append((slot, bundle))
            if launches:
                if not _persist_kaggle(deadline):
                    break
                for slot, bundle in launches:
                    try:
                        pushed_ver = push_kernel_versioned(bundle, timeout_seconds=1800)
                    except Exception as exc:
                        print(f"[warn] Kaggle push unconfirmed for slot {slot}: {exc}",
                              file=sys.stderr)
                    else:
                        if pushed_ver is not None:
                            kaggle_active[slot].update(version=pushed_ver, status="running")
                _persist_kaggle(deadline)

        time.sleep(poll_sleep)

    # Drain active Kaggle slots up to 12 minutes before exiting to avoid orphaning finished chunks
    drain_until = time.monotonic() + 720.0
    while kaggle_active and time.monotonic() < drain_until:
        for slot in list(kaggle_active):
            if time.monotonic() >= drain_until:
                break
            _service_kaggle_slot(slot, drain_until)
        if kaggle_active:
            time.sleep(20.0)

    if args.enable_kaggle:
        _persist_kaggle(drain_until)

    local_thread.join(timeout=30.0)
    is_complete = expected_ids.issubset(completed_ids)
    status = {
        "complete": is_complete,
        "completed_chunks": len(completed_ids & expected_ids),
        "total_chunks": len(chunks),
    }
    (work_dir / "backfill_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def _generate_dataset_readme(manifest: dict) -> str:
    return (
        "# Bitfinex Spot, Margin & Funding Vortex Dataset (2021-Present)\n\n"
        f"- **License:** CC BY-NC-ND 4.0\n"
        f"- **Generated:** `{manifest.get('generated_at_utc')}`\n"
        f"- **Files:** `{manifest.get('file_count')}` compact `.vortex` partitions\n"
        f"- **Total Rows:** `{manifest.get('total_rows')}`\n\n"
        "## Tables & Conventions\n"
        "- `data/exchange_heartbeat_1m/{year}.vortex`: Multi-signal exchange liveness.\n"
        "- `data/ohlcv_1m/{pair}/{year}.vortex`: 1m OHLCV (`bar_status`: 0=observed, "
        "1=no_trade_ffill when exchange alive, 2=missing_source NULL).\n"
        "- `data/positions_1m/{pair}/{year}.vortex`: Margin long/short sizes with independent "
        "`long_status`/`short_status` (0=observed, 2=missing_source).\n"
        "- `data/funding_rates_1m/{fcur}/{agg}/{year}.vortex`: `a30_p2_p30` & `a120_p2_p120`.\n"
        "- `data/funding_metrics_1m/{fcur}/{year}.vortex`: `funding_size`, `credits_size`, ratio.\n"
        "- `data/funding_pair_credits_1m/{fcur}/{pair}/{year}.vortex`: Per-pair credits used.\n"
        "- `data/funding_stats_1h/{fcur}/{year}.vortex`: Hourly `:05:00 UTC` FRR "
        "(`frr_raw` 1/365 unit, `frr_daily`, `frr_apr`).\n"
        "- `data/liquidations/{year}.vortex`: Spot, margin, and futures lifecycle events "
        "with `is_target_pair` and `is_futures` flags.\n"
    )


def _write_partitioned_table(
    table: pa.Table,
    out_pattern_dir: Path,
) -> None:
    parts = partition_table_by_year(table)
    for yr, sub in parts.items():
        write_vortex_compact(sub, out_pattern_dir / f"{yr}.vortex")


def _index_chunk_files_by_series(
    metas: dict[str, dict], raw_dir: Path
) -> dict[str, list[tuple[Path, str | None]]]:
    """Index raw chunk Parquet paths by series_id without loading row data into RAM."""
    by_series: dict[str, list[tuple[Path, str | None]]] = {}
    for cid, meta in sorted(metas.items()):
        pq_path = raw_dir / f"{cid}.parquet"
        if not pq_path.exists():
            raise RuntimeError(f"Missing chunk Parquet file for {cid}: {pq_path}")
        by_series.setdefault(meta["series_id"], []).append((pq_path, meta.get("sha256")))
    return by_series


def _load_series_rows(
    index: dict[str, list[tuple[Path, str | None]]], series_id: str
) -> list[list]:
    """Stream raw rows for a single series from its Parquet chunk shards."""
    rows: list[list] = []
    for pq_path, expected_sha in index.get(series_id, []):
        rows.extend(read_raw_chunk_parquet(pq_path, expected_sha256=expected_sha))
    return rows


def _observed_timestamps(rows: list[list], field_count: int) -> set[int]:
    """Count only usable source observations as exchange-liveness signals."""
    return {
        int(row[0]) for row in rows
        if len(row) >= field_count
        and all(type(value) in (int, float) and math.isfinite(value) for value in row[:field_count])
    }


def cmd_build_lakehouse(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    state_dir = Path(args.state_dir) if args.state_dir else None
    state_manifest = state_dir / "manifest.json" if state_dir else None
    baseline = None
    if state_manifest and state_manifest.exists():
        data = json.loads(state_manifest.read_text(encoding="utf-8"))
        baseline = data if data.get("files") else None
    journal = PublicationJournal(
        out_dir.parent / "work" / "publication",
        f"{args.kaggle_owner}/{args.kaggle_slug}",
        args.publish_journal_repo,
        args.release_tag,
        store=KaggleCheckpointStore(f"{args.checkpoint_dataset}-publication")
        if getattr(args, "checkpoint_dataset", None) else None,
    )
    if args.publish_kaggle:
        validate_kaggle_metadata(owner=args.kaggle_owner, slug=args.kaggle_slug)
        current_version = current_dataset_version(
            journal.dataset_ref, allow_create=baseline is None
        )
        if current_version is not None:
            recovered = reconcile_publication(journal, baseline, current_version)
            if state_dir and state_manifest:
                write_verified_state(
                    state_manifest, state_dir / "sync_state.json", recovered or baseline
                )
            print(f"Kaggle dataset already exists at verified version {current_version}.")
            return
        if baseline is not None:
            raise RuntimeError(
                "Refusing a new Kaggle bootstrap with an existing repository baseline"
            )
        recovered = recover_pending_publication(journal, None, None)
        if recovered is not None:
            if state_dir and state_manifest:
                write_verified_state(state_manifest, state_dir / "sync_state.json", recovered)
            print("Recovered a previously submitted initial Kaggle version.")
            return

    raw_dir = Path(args.raw_dir)
    requested_end = parse_utc_to_ms(args.end_utc) if args.end_utc else None
    if requested_end is not None and requested_end % MINUTE_MS:
        raise ValueError("The explicit candle cutoff must be a UTC minute boundary")
    end_ms = requested_end if requested_end is not None else floor_completed_minute_ms()
    collection_end_ms = end_ms + MINUTE_MS
    start_ms = START_2021_MS
    tm_chunks = None
    tasks_manifest = Path(args.tasks_manifest) if args.tasks_manifest else None
    checkpoint_dataset = getattr(args, "checkpoint_dataset", None)
    if checkpoint_dataset and (args.download_repo or tasks_manifest is None):
        raise ValueError("Kaggle assembly needs the frozen manifest and one checkpoint backend")
    if args.download_repo and tasks_manifest is None:
        plan_dir = raw_dir / "requested"
        download_release_asset_matches(
            args.download_repo, args.release_tag, plan_dir, "tasks_manifest.json"
        )
        tasks_manifest = plan_dir / "tasks_manifest.json"
    if tasks_manifest is not None:
        tm = json.loads(tasks_manifest.read_text(encoding="utf-8"))
        collection_end_ms = int(tm["end_ms"])
        end_ms = floor_completed_minute_ms(collection_end_ms)
        if requested_end is not None and requested_end != end_ms:
            raise ValueError(
                f"Explicit candle cutoff {requested_end} conflicts with the tasks manifest "
                f"(derived candle cutoff {end_ms})"
            )
        tm_chunks = [ChunkSpec.from_dict(c) for c in tm.get("chunks", [])]
        if not tm_chunks or len({chunk.chunk_id for chunk in tm_chunks}) != len(tm_chunks):
            raise ValueError("Tasks manifest must contain unique checkpoint chunks")
        start_ms = int(tm.get("start_ms", _backfill_start(tm_chunks)))
        if any(
            not start_ms <= chunk.start_ms < chunk.end_ms <= collection_end_ms
            for chunk in tm_chunks
        ):
            raise ValueError("Tasks manifest has checkpoints outside its frozen backfill scope")
    if args.download_repo:
        assert tm_chunks is not None
        download_manifested_checkpoints(args.download_repo, args.release_tag, raw_dir, tm_chunks)
    if checkpoint_dataset:
        assert tm_chunks is not None
        KaggleBackfillCheckpoints(
            checkpoint_dataset, args.checkpoint_gh_slots,
        ).restore(raw_dir, tm_chunks)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = read_completed_chunk_metadata(raw_dir)
    if tm_chunks is not None:
        expected_ids = [c.chunk_id for c in tm_chunks]
        missing = [
            cid
            for cid in expected_ids
            if cid not in metas or not (raw_dir / f"{cid}.parquet").exists()
        ]
        if missing:
            raise RuntimeError(
                f"Missing incomplete chunks ({len(missing)}): {missing[:10]}"
            )
        scoped_metas: dict[str, dict] = {}
        for c in tm_chunks:
            m = metas[c.chunk_id]
            if any(
                m.get(key) != value for key, value in c.to_dict().items() if key != "priority"
            ):
                raise RuntimeError(
                    f"Checkpoint metadata mismatch for {c.chunk_id}: "
                    f"expected ({c.series_id}, {c.start_ms}, {c.end_ms})"
                )
            scoped_metas[c.chunk_id] = m
        metas = scoped_metas

    meta_list = list(metas.values())
    chunk_index = _index_chunk_files_by_series(metas, raw_dir)

    futures_symbols = set(json.loads(Path(args.futures_json).read_text(encoding="utf-8")))
    discoveries_raw = json.loads(Path(args.discovery_json).read_text(encoding="utf-8"))
    discoveries = {k: SeriesDiscovery.from_dict(v) for k, v in discoveries_raw.items()}

    # Step 1: Load ONLY the 9 heartbeat series to build exchange_heartbeat_1m, then discard rows
    hb_candles = {
        sym: _observed_timestamps(_load_series_rows(chunk_index, f"ohlcv:{sym}"), 6)
        for sym in HEARTBEAT_CANDLE_SYMBOLS
    }
    hb_stats1 = {}
    for key in HEARTBEAT_STATS1_KEYS:
        if key.startswith("pos.size:1m:"):
            _, _, sym, side = key.split(":")
            sid = f"pos:{sym}:{side}"
        else:
            metric, _, fc = key.split(":")
            sid = f"fmetric:{fc}:{metric}"
        hb_stats1[key] = _observed_timestamps(_load_series_rows(chunk_index, sid), 2)

    hb_table = build_exchange_heartbeat(start_ms, end_ms, hb_candles, hb_stats1)
    del hb_candles, hb_stats1
    _write_partitioned_table(hb_table, out_dir / "data" / "exchange_heartbeat_1m")
    hb_ts = pc.cast(hb_table["ts_utc"], pa.int64()).to_pylist()
    hb_alive = hb_table["exchange_alive"].to_pylist()
    alive_set = {ts for ts, alive in zip(hb_ts, hb_alive, strict=True) if alive}
    del hb_table, hb_ts, hb_alive

    anomalies: dict[str, int] = {}

    def _merge_anom(src: dict[str, int]) -> None:
        for k, v in src.items():
            anomalies[k] = anomalies.get(k, 0) + v

    # Step 2: Stream and clean one series/pair at a time to keep RAM bounded
    for pair in TRADING_PAIRS:
        sid = f"ohlcv:{pair.symbol}"
        disc = discoveries.get(sid)
        raw_c = _load_series_rows(chunk_index, sid)
        res = clean_candles_1m(
            raw_c,
            disc.earliest_ms if disc else None,
            end_ms,
            alive_set,
            covered_minutes_from_chunks(meta_list, sid, merge=False),
        )
        del raw_c
        _merge_anom(res.anomalies)
        _write_partitioned_table(res.table, out_dir / "data" / "ohlcv_1m" / pair.slug)

        if pair.margin_eligible:
            lsid, rsid = f"pos:{pair.symbol}:long", f"pos:{pair.symbol}:short"
            l_rows = _load_series_rows(chunk_index, lsid)
            r_rows = _load_series_rows(chunk_index, rsid)
            pres = clean_positions_1m(
                l_rows,
                r_rows,
                end_ms,
                covered_minutes_from_chunks(meta_list, lsid),
                covered_minutes_from_chunks(meta_list, rsid),
            )
            del l_rows, r_rows
            _merge_anom(pres.anomalies)
            _write_partitioned_table(pres.table, out_dir / "data" / "positions_1m" / pair.slug)

    for fc in FUNDING_CURRENCIES:
        for agg in FUNDING_AGGREGATIONS:
            sid = f"frate:{fc}:{agg.slug}"
            disc = discoveries.get(sid)
            raw_f = _load_series_rows(chunk_index, sid)
            fres = clean_candles_1m(
                raw_f,
                disc.earliest_ms if disc else None,
                end_ms,
                alive_set,
                covered_minutes_from_chunks(meta_list, sid, merge=False),
            )
            del raw_f
            _merge_anom(fres.anomalies)
            _write_partitioned_table(
                fres.table, out_dir / "data" / "funding_rates_1m" / fc / agg.slug
            )

        fsid, csid = f"fmetric:{fc}:funding.size", f"fmetric:{fc}:credits.size"
        f_rows = _load_series_rows(chunk_index, fsid)
        c_rows = _load_series_rows(chunk_index, csid)
        fmres = clean_funding_metrics_1m(
            f_rows,
            c_rows,
            end_ms,
            covered_minutes_from_chunks(meta_list, fsid),
            covered_minutes_from_chunks(meta_list, csid),
        )
        del f_rows, c_rows
        _merge_anom(fmres.anomalies)
        _write_partitioned_table(fmres.table, out_dir / "data" / "funding_metrics_1m" / fc)

        hsid = f"funding_stats:{fc}"
        h_rows = _load_series_rows(chunk_index, hsid)
        hres = clean_funding_stats_1h(
            h_rows,
            end_ms,
            covered_minutes_from_chunks(meta_list, hsid),
        )
        del h_rows
        _merge_anom(hres.anomalies)
        _write_partitioned_table(hres.table, out_dir / "data" / "funding_stats_1h" / fc)

    for fc, pair_sym in PAIR_CREDITS_COMBINATIONS:
        sid = f"fcred:{fc}:{pair_sym}"
        disc = discoveries.get(sid)
        c_rows = _load_series_rows(chunk_index, sid)
        cres = clean_pair_credits_1m(
            c_rows,
            disc.earliest_ms if disc else None,
            end_ms,
            covered_minutes_from_chunks(meta_list, sid),
        )
        del c_rows
        _merge_anom(cres.anomalies)
        _write_partitioned_table(
            cres.table, out_dir / "data" / "funding_pair_credits_1m" / fc / symbol_to_slug(pair_sym)
        )

    liq_overflow_ts = sorted(
        {
            int(ts)
            for m in meta_list
            if m.get("endpoint_family") == "liquidations"
            for ts in m.get("overflow_timestamps_ms", [])
        }
    )
    liq_overflow_count = max(
        len(liq_overflow_ts),
        sum(
            int(m.get("ms_overflow_warnings", 0))
            for m in meta_list
            if m.get("endpoint_family") == "liquidations"
        ),
    )
    if liq_overflow_count > 0:
        anomalies["liquidations_ms_overflow"] = liq_overflow_count
        if not getattr(args, "allow_unresolved_overflow", False):
            raise RuntimeError(
                f"Unresolved liquidation 500-event millisecond overflow ({liq_overflow_count} "
                f"occurrence(s)) at timestamps {liq_overflow_ts}; pass "
                "--allow-unresolved-overflow to publish with completeness_verified=false."
            )

    liq_rows = [
        row for row in _load_series_rows(chunk_index, "liquidations:global")
        if start_ms <= int(row[2]) < collection_end_ms
    ]
    liq_res = clean_liquidations(
        liq_rows,
        futures_symbols=futures_symbols,
        target_symbols=TARGET_PAIR_SYMBOLS,
    )
    del liq_rows
    _merge_anom(liq_res.anomalies)
    _write_partitioned_table(liq_res.table, out_dir / "data" / "liquidations")

    write_dataset_metadata(
        out_dir, owner=args.kaggle_owner, slug=args.kaggle_slug, private=args.private_dataset,
    )
    manifest = build_dataset_manifest(
        out_dir,
        end_ms,
        args.version_label,
        anomalies=anomalies,
        unresolved_overflow_timestamps_ms=liq_overflow_ts,
        collection_end_exclusive_ms=collection_end_ms,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(_generate_dataset_readme(manifest), encoding="utf-8")

    prev = (
        json.loads(Path(args.prev_manifest).read_text(encoding="utf-8"))
        if args.prev_manifest else None
    )
    errs = validate_zero_loss_upgrade(prev, manifest, out_dir)
    if errs:
        raise RuntimeError("Pre-publish zero-loss check failed:\n" + "\n".join(errs))

    if args.publish_kaggle:
        confirmed = publish_verified(journal, out_dir, None, manifest, current_version=None)
        if state_dir and state_manifest:
            write_verified_state(state_manifest, state_dir / "sync_state.json", confirmed)


def _splice_year_tables(
    existing_path: Path,
    new_table: pa.Table,
    overlap_start_ms: int,
    allow_observation_corrections: bool = False,
) -> pa.Table:
    """Replace overlap only after verifying the prior observations are still present."""
    new_ts = pc.cast(new_table["ts_utc"], pa.int64())
    suffix = new_table.filter(pc.greater_equal(new_ts, overlap_start_ms))
    if not existing_path.exists():
        return suffix
    old_tbl = read_vortex_table(existing_path)
    old_fields = tuple(old_tbl.column_names)
    aligned = align_partition_schema(old_tbl, new_table.schema)
    ts_old = pc.cast(aligned["ts_utc"], pa.int64())
    prefix = aligned.filter(pc.less(ts_old, overlap_start_ms))
    old_overlap = aligned.filter(pc.greater_equal(ts_old, overlap_start_ms))
    if old_overlap.num_rows:
        _verify_overlap_observations(
            old_overlap, suffix, old_fields, allow_observation_corrections
        )
    return pa.concat_tables([prefix, suffix])


class OverlapObservationError(RuntimeError):
    def __init__(self, message: str, stream: str | None = None) -> None:
        super().__init__(message)
        self.stream = stream


def _verify_overlap_observations(
    old: pa.Table, new: pa.Table, original_fields: tuple[str, ...], allow_corrections: bool
) -> None:
    dual_streams = {
        "long_status": ("pos_long",),
        "short_status": ("pos_short",),
        "funding_status": ("funding_size",),
        "credits_status": ("credits_size",),
    }
    values = tuple(
        col for col in original_fields if col not in {"ts_utc", "bar_status", "row_status"}
    )
    streams = [
        (status, 0, fields)
        for status, fields in {
            **dual_streams,
            "bar_status": values,
            "row_status": values,
        }.items()
        if status in original_fields
    ]
    if "exchange_alive" in original_fields:
        streams.append(("exchange_alive", True, ()))
    if not streams:
        # Liquidations can have multiple lifecycle events at the exact same timestamp.
        old_rows = Counter(zip(*(old[name].to_pylist() for name in original_fields), strict=True))
        new_rows = Counter(zip(*(new[name].to_pylist() for name in original_fields), strict=True))
        lost = old_rows - new_rows
        if lost:
            raise OverlapObservationError(
                f"Overlap dropped {lost.total()} prior liquidation event(s)"
            )
        return

    if pc.count_distinct(new["ts_utc"]).as_py() != new.num_rows:
        raise OverlapObservationError("Overlap contains duplicate or null observation timestamps")
    for status, observed, fields in streams:
        prior = old.filter(pc.equal(old[status], observed))
        current = new.filter(pc.equal(new[status], observed))
        if not prior.num_rows:
            continue
        indices = pc.index_in(prior["ts_utc"], value_set=current["ts_utc"])
        if indices.null_count:
            raise OverlapObservationError(
                f"Overlap dropped {indices.null_count} prior {status} observation(s)", status,
            )
        if not allow_corrections:
            for field in fields:
                if not prior[field].equals(pc.take(current[field], indices)):
                    raise OverlapObservationError(
                        f"Overlap changed a prior {status} observation in {field}; "
                        "use --allow-observation-corrections after verifying the correction",
                        status,
                    )


def _last_close_in_file(existing_path: Path, before_ms: int) -> tuple[bool, float | None]:
    """Return (has_rows_before_cutoff, last_close_before_cutoff) so outages block lookback."""
    if not existing_path.exists():
        return False, None
    tbl = read_vortex_table(existing_path, columns=["ts_utc", "close"])
    if tbl.num_rows == 0:
        return False, None
    ts_int = pc.cast(tbl["ts_utc"], pa.int64())
    filtered = tbl.filter(pc.less(ts_int, before_ms))
    if filtered.num_rows == 0:
        return False, None
    last_val = filtered["close"][filtered.num_rows - 1].as_py()
    return True, (float(last_val) if last_val is not None else None)


def _seed_prev_close(base_dir: Path, start_year: int, before_ms: int) -> float | None:
    """Look back across current and prior year partitions down to 2021 unless interrupted by gap."""
    for yr in range(start_year, 2020, -1):
        has_rows, val = _last_close_in_file(base_dir / f"{yr}.vortex", before_ms)
        if has_rows:
            return val
    return None


def cmd_incremental_sync(args: argparse.Namespace) -> None:
    state_path = Path(args.sync_state)
    prev_manifest_path = Path(args.prev_manifest)
    sync_state = json.loads(state_path.read_text(encoding="utf-8"))
    prev_manifest = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
    if not prev_manifest.get("files"):
        print("Baseline manifest is empty; run initial backfill before incremental sync.")
        return

    staging_dir = Path(args.staging_dir)
    dataset_ref = f"{args.kaggle_owner}/{args.kaggle_slug}"
    checkpoint_dataset = getattr(args, "checkpoint_dataset", None)
    journal = PublicationJournal(
        staging_dir.parent / "work" / "publication", dataset_ref, args.publish_journal_repo,
        store=KaggleCheckpointStore(f"{checkpoint_dataset}-publication")
        if checkpoint_dataset and not args.dry_run else None,
    )
    current_version = None
    if not (args.skip_download and args.dry_run):
        current_version = current_dataset_version(dataset_ref)
        if current_version is None:
            raise RuntimeError(f"Kaggle baseline dataset is missing: {dataset_ref}")
        recovered = reconcile_publication(journal, prev_manifest, current_version)
        if recovered is not None or (
            int(sync_state.get("last_successful_sync_ms") or 0) != prev_manifest["target_end_ms"]
        ):
            if not args.dry_run:
                write_verified_state(prev_manifest_path, state_path, recovered or prev_manifest)
            print(f"Verified published Kaggle version {current_version} for state reconciliation.")
            return

    now_ms = floor_completed_minute_ms()
    collection_end_ms = now_ms + MINUTE_MS
    last_sync_ms = int(sync_state.get("last_successful_sync_ms") or 0)
    if (
        not args.force
        and last_sync_ms > 0
        and now_ms // DAY_MS <= last_sync_ms // DAY_MS
    ):
        print("Skipping sync: no new UTC day since the last successful sync.")
        return

    staging_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        download_dataset_files(f"{dataset_ref}/{current_version}", staging_dir)

    # Verify SHA256 of ALL downloaded files against baseline manifest before modifying anything
    staged_baseline = build_dataset_manifest(staging_dir, now_ms, "baseline-check")
    pre_errs = validate_zero_loss_upgrade(
        prev_manifest, staged_baseline, staging_dir, active_year=9999,
    )
    if set(staged_baseline["files"]) - set(prev_manifest["files"]):
        pre_errs.append("Staging contains partitions outside the verified Kaggle baseline")
    if pre_errs:
        raise RuntimeError("Existing dataset baseline failed verification:\n" + "\n".join(pre_errs))

    prev_end_ms = int(prev_manifest.get("target_end_ms") or START_2021_MS)
    overlap_start_ms = max(START_2021_MS, ((prev_end_ms - 3_600_000) // MINUTE_MS) * MINUTE_MS)
    if now_ms <= prev_end_ms:
        print("Already up to date.")
        return
    checkpoints = SyncCheckpoints(
        staging_dir.parent / "work" / "incremental", prev_manifest,
        args.publish_journal_repo if not args.dry_run else None, dataset_ref,
        store=KaggleCheckpointStore(f"{checkpoint_dataset}-sync")
        if checkpoint_dataset and not args.dry_run else None,
    )
    collection_end_ms = checkpoints.freeze_end(collection_end_ms)
    now_ms = floor_completed_minute_ms(collection_end_ms)
    if now_ms <= prev_end_ms:
        raise RuntimeError("Saved incremental window does not advance the published watermark")

    # Extra 60s slack for funding_stats so :04:45Z snapshots snapping to :05:00Z are captured
    fstats_start_ms = max(START_2021_MS, overlap_start_ms - MINUTE_MS)

    # Fetch delta concurrently across the 3 independent rate buckets (candles, stats_group, liqs)
    delta_rows: dict[str, list[list]] = {}
    liq_overflow_ts: list[int] = []
    liq_overflow_warnings = 0
    delta_lock = threading.Lock()
    futures_symbols: set[str] = set()

    def _fetch_group(chunks: list[ChunkSpec]) -> None:
        nonlocal liq_overflow_warnings
        with BitfinexClient() as client:
            for chunk in chunks:
                sid = chunk.series_id
                rows, cursor, overflows, complete = checkpoints.load(chunk)
                if not complete:
                    rows, overflows = _fetch_chunk_rows(
                        client,
                        chunk,
                        resume_rows=rows,
                        resume_cursor=cursor,
                        resume_overflows=overflows,
                        on_progress=lambda items, next_cursor, overflow, current=chunk:
                            checkpoints.save(current, items, next_cursor, overflow),
                    )
                    checkpoints.save(chunk, rows, None, overflows, complete=True)
                with delta_lock:
                    delta_rows[sid] = rows
                    if chunk.endpoint_family == "liquidations":
                        liq_overflow_warnings += len(overflows)
                        liq_overflow_ts.extend(overflows)

    candle_tasks = [
        (f"ohlcv:{p.symbol}", "candles", "candles", (p.symbol, "")) for p in TRADING_PAIRS
    ] + [
        (f"frate:{fc}:{agg.slug}", "candles", "candles", (fc, agg.key_suffix))
        for fc in FUNDING_CURRENCIES
        for agg in FUNDING_AGGREGATIONS
    ]
    stats_tasks = (
        [
            (f"pos:{p.symbol}:{side}", "stats1", "stats1", (p.symbol, side))
            for p in TRADING_PAIRS
            if p.margin_eligible
            for side in ("long", "short")
        ]
        + [
            (f"fmetric:{fc}:{k}", "stats1", "stats1", (fc, k))
            for fc in FUNDING_CURRENCIES
            for k in ("funding.size", "credits.size")
        ]
        + [
            (f"fcred:{fc}:{sym}", "stats1", "stats1", (fc, f"credits.sym:{sym}"))
            for fc, sym in PAIR_CREDITS_COMBINATIONS
        ]
        + [
            (f"funding_stats:{fc}", "funding_stats", "funding_stats", (fc, ""))
            for fc in FUNDING_CURRENCIES
        ]
    )
    liq_tasks = [("liquidations:global", "liquidations", "liquidations", ("global", ""))]
    grouped_chunks: list[list[ChunkSpec]] = []
    for task_group in (candle_tasks, stats_tasks, liq_tasks):
        group: list[ChunkSpec] = []
        for sid, fam, bucket, (sym, extra) in task_group:
            start = fstats_start_ms if fam == "funding_stats" else overlap_start_ms
            group.append(ChunkSpec(
                make_chunk_id(sid, start, collection_end_ms),
                sid, fam, bucket, sym, extra, start, collection_end_ms, 0,
            ))
        grouped_chunks.append(group)
    delta_chunks = {chunk.series_id: chunk for group in grouped_chunks for chunk in group}
    checkpoints.register_chunks(list(delta_chunks.values()))

    with BitfinexClient() as conf_client:
        futures_symbols = fetch_futures_symbol_set(conf_client)

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_fetch_group, group) for group in grouped_chunks]
            for fut in futs:
                fut.result()
    finally:
        checkpoints.flush()

    # Build delta heartbeat and splice active years
    heartbeat_series = [f"ohlcv:{sym}" for sym in HEARTBEAT_CANDLE_SYMBOLS]
    hb_candles = {
        sym: _observed_timestamps(delta_rows[f"ohlcv:{sym}"], 6)
        for sym in HEARTBEAT_CANDLE_SYMBOLS
    }
    hb_stats1 = {}
    for key in HEARTBEAT_STATS1_KEYS:
        if key.startswith("pos.size:1m:"):
            _, _, sym, side = key.split(":")
            sid = f"pos:{sym}:{side}"
        else:
            metric, _, fc = key.split(":")
            sid = f"fmetric:{fc}:{metric}"
        hb_stats1[key] = _observed_timestamps(delta_rows[sid], 2)
        heartbeat_series.append(sid)

    def _write_sync_partition(
        table: pa.Table, target: Path, *series: str, by_stream: dict[str, str] | None = None,
    ) -> None:
        try:
            updated = _splice_year_tables(
                target, table, overlap_start_ms,
                allow_observation_corrections=args.allow_observation_corrections,
            )
        except OverlapObservationError as exc:
            affected = (by_stream or {}).get(exc.stream or "")
            for sid in (affected,) if affected else series:
                checkpoints.invalidate(delta_chunks[sid])
            raise
        write_vortex_compact(updated, target)

    def _splice_partitioned(
        table: pa.Table, base_dir: Path, *series: str, by_stream: dict[str, str] | None = None,
    ) -> None:
        for yr, sub in partition_table_by_year(table).items():
            _write_sync_partition(sub, base_dir / f"{yr}.vortex", *series, by_stream=by_stream)

    hb_delta = build_exchange_heartbeat(overlap_start_ms, now_ms, hb_candles, hb_stats1)
    _splice_partitioned(
        hb_delta, staging_dir / "data" / "exchange_heartbeat_1m", *heartbeat_series,
    )

    hb_ts = pc.cast(hb_delta["ts_utc"], pa.int64()).to_pylist()
    hb_alive = hb_delta["exchange_alive"].to_pylist()
    alive_set = {ts for ts, a in zip(hb_ts, hb_alive, strict=True) if a}
    delta_cov = [(overlap_start_ms, collection_end_ms)]
    fstats_cov = [(fstats_start_ms, collection_end_ms)]

    anomalies: dict[str, int] = {}

    def _merge_anom(src: dict[str, int]) -> None:
        for k, v in src.items():
            anomalies[k] = anomalies.get(k, 0) + v

    for pair in TRADING_PAIRS:
        base = staging_dir / "data" / "ohlcv_1m" / pair.slug
        cur_yr = dt.datetime.fromtimestamp(overlap_start_ms / 1000, dt.UTC).year
        seed = _seed_prev_close(base, cur_yr, overlap_start_ms)
        res = clean_candles_1m(
            delta_rows[f"ohlcv:{pair.symbol}"],
            overlap_start_ms,
            now_ms,
            alive_set,
            delta_cov,
            seed_prev_close=seed,
        )
        _merge_anom(res.anomalies)
        _splice_partitioned(res.table, base, f"ohlcv:{pair.symbol}")

        if pair.margin_eligible:
            long_sid, short_sid = f"pos:{pair.symbol}:long", f"pos:{pair.symbol}:short"
            pres = clean_positions_1m(
                delta_rows[f"pos:{pair.symbol}:long"],
                delta_rows[f"pos:{pair.symbol}:short"],
                now_ms,
                delta_cov,
                delta_cov,
                start_ms=overlap_start_ms,
            )
            _merge_anom(pres.anomalies)
            _splice_partitioned(
                pres.table, staging_dir / "data" / "positions_1m" / pair.slug,
                long_sid, short_sid, by_stream={"long_status": long_sid, "short_status": short_sid},
            )

    for fc in FUNDING_CURRENCIES:
        for agg in FUNDING_AGGREGATIONS:
            base = staging_dir / "data" / "funding_rates_1m" / fc / agg.slug
            cur_yr = dt.datetime.fromtimestamp(overlap_start_ms / 1000, dt.UTC).year
            seed = _seed_prev_close(base, cur_yr, overlap_start_ms)
            fres = clean_candles_1m(
                delta_rows[f"frate:{fc}:{agg.slug}"],
                overlap_start_ms,
                now_ms,
                alive_set,
                delta_cov,
                seed_prev_close=seed,
            )
            _merge_anom(fres.anomalies)
            _splice_partitioned(fres.table, base, f"frate:{fc}:{agg.slug}")

        fmres = clean_funding_metrics_1m(
            delta_rows[f"fmetric:{fc}:funding.size"],
            delta_rows[f"fmetric:{fc}:credits.size"],
            now_ms,
            delta_cov,
            delta_cov,
            start_ms=overlap_start_ms,
        )
        _merge_anom(fmres.anomalies)
        funding_sid, credits_sid = f"fmetric:{fc}:funding.size", f"fmetric:{fc}:credits.size"
        _splice_partitioned(
            fmres.table, staging_dir / "data" / "funding_metrics_1m" / fc, funding_sid, credits_sid,
            by_stream={"funding_status": funding_sid, "credits_status": credits_sid},
        )

        hres = clean_funding_stats_1h(
            delta_rows[f"funding_stats:{fc}"],
            now_ms,
            fstats_cov,
            start_ms=overlap_start_ms,
        )
        _merge_anom(hres.anomalies)
        _splice_partitioned(
            hres.table, staging_dir / "data" / "funding_stats_1h" / fc, f"funding_stats:{fc}",
        )

    for fc, pair_sym in PAIR_CREDITS_COMBINATIONS:
        cres = clean_pair_credits_1m(
            delta_rows[f"fcred:{fc}:{pair_sym}"], overlap_start_ms, now_ms, delta_cov
        )
        _merge_anom(cres.anomalies)
        _splice_partitioned(
            cres.table,
            staging_dir / "data" / "funding_pair_credits_1m" / fc / symbol_to_slug(pair_sym),
            f"fcred:{fc}:{pair_sym}",
        )

    liq_res = clean_liquidations(
        delta_rows["liquidations:global"],
        futures_symbols=futures_symbols,
        target_symbols=TARGET_PAIR_SYMBOLS,
    )
    _merge_anom(liq_res.anomalies)
    liq_years = partition_table_by_year(liq_res.table)
    for name, info in prev_manifest["files"].items():
        if name.startswith("data/liquidations/") and (
            info.get("max_ts_ms") is not None and info["max_ts_ms"] >= overlap_start_ms
        ):
            liq_years.setdefault(int(Path(name).stem), liq_res.table.slice(0, 0))
    for yr, sub in liq_years.items():
        target = staging_dir / "data" / "liquidations" / f"{yr}.vortex"
        _write_sync_partition(sub, target, "liquidations:global")

    if liq_overflow_warnings > 0:
        anomalies["liquidations_ms_overflow"] = liq_overflow_warnings
        if not getattr(args, "allow_unresolved_overflow", False):
            checkpoints.invalidate(delta_chunks["liquidations:global"])
            raise RuntimeError(
                f"Unresolved liquidation 500-event millisecond overflow ({liq_overflow_warnings}) "
                f"at timestamps {sorted(set(liq_overflow_ts))}"
            )

    active_yr = dt.datetime.fromtimestamp(overlap_start_ms / 1000, dt.UTC).year
    version_label = dt.datetime.fromtimestamp(now_ms / 1000, dt.UTC).strftime("sync-%Y-%m-%d")
    write_dataset_metadata(
        staging_dir, owner=args.kaggle_owner, slug=args.kaggle_slug, private=args.private_dataset,
    )
    combined_overflows = sorted(
        set(prev_manifest.get("unresolved_overflow_timestamps_ms", [])) | set(liq_overflow_ts)
    )
    if prev_manifest.get("completeness_verified") is False:
        prior_overflows = prev_manifest.get("anomalies", {}).get("liquidations_ms_overflow", 1)
        anomalies["liquidations_ms_overflow"] = max(
            1, prior_overflows, anomalies.get("liquidations_ms_overflow", 0),
        )
    new_manifest = build_dataset_manifest(
        staging_dir,
        now_ms,
        version_label,
        anomalies=anomalies,
        unresolved_overflow_timestamps_ms=combined_overflows,
        collection_end_exclusive_ms=collection_end_ms,
    )
    (staging_dir / "manifest.json").write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    (staging_dir / "README.md").write_text(_generate_dataset_readme(new_manifest), encoding="utf-8")

    errs = validate_zero_loss_upgrade(
        prev_manifest, new_manifest, staging_dir, active_year=active_yr
    )
    if errs:
        raise RuntimeError("Zero-loss pre-publish gate blocked upload:\n" + "\n".join(errs))

    if not args.dry_run:
        confirmed = publish_verified(
            journal, staging_dir, prev_manifest, new_manifest, current_version
        )
        write_verified_state(prev_manifest_path, state_path, confirmed)


def cmd_verify_staging(args: argparse.Namespace) -> None:
    staging_dir = Path(args.staging_dir)
    prev = (
        json.loads(Path(args.prev_manifest).read_text(encoding="utf-8"))
        if args.prev_manifest
        else None
    )
    cur = build_dataset_manifest(staging_dir, floor_completed_minute_ms(), "verify")
    errs = validate_zero_loss_upgrade(prev, cur, staging_dir, active_year=args.active_year)
    if errs:
        print("\n".join(errs), file=sys.stderr)
        sys.exit(1)
    print(f"Verified OK: {cur['file_count']} files, {cur['total_rows']} rows.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bfx-lakehouse")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("discover")
    d.add_argument("--start-utc", default=str(START_2021_MS))
    d.add_argument("--end-utc", default=None)
    d.add_argument("--out-dir", required=True)
    d.set_defaults(func=cmd_discover)

    pb = sub.add_parser("plan-backfill")
    pb.add_argument("--discovery", required=True)
    pb.add_argument("--end-utc", default=None)
    pb.add_argument("--start-utc", default=None)
    pb.add_argument("--out", required=True)
    pb.set_defaults(func=cmd_plan_backfill)

    prep = sub.add_parser("prepare-backfill")
    prep.add_argument("--repo", required=True)
    prep.add_argument("--work-dir", required=True)
    prep.add_argument("--release-tag", default="checkpoints-v1")
    prep.add_argument("--checkpoint-dataset", default=None)
    prep.add_argument("--start-utc", default=str(START_2021_MS))
    prep.add_argument("--end-utc", default=None)
    prep.set_defaults(func=cmd_prepare_backfill)

    rw = sub.add_parser("run-worker")
    rw.add_argument("--manifest", required=True)
    rw.add_argument("--out-dir", required=True)
    rw.add_argument("--chunk-ids", default=None)
    rw.add_argument("--release-repo", default=None)
    rw.add_argument("--release-tag", default="checkpoints-v1")
    rw.add_argument("--checkpoint-dataset", default=None)
    rw.add_argument("--checkpoint-slot", type=int)
    rw.add_argument("--checkpoint-plan-version", type=int)
    rw.add_argument("--resume-kaggle-partials", default=None)
    rw.add_argument("--max-minutes", type=float, default=25.0)
    rw.set_defaults(func=cmd_run_worker)

    ob = sub.add_parser("orchestrate-backfill")
    ob.add_argument("--repo", required=True)
    ob.add_argument("--manifest", required=True)
    ob.add_argument("--work-dir", required=True)
    ob.add_argument("--release-tag", default="checkpoints-v1")
    ob.add_argument("--checkpoint-dataset", default=None)
    ob.add_argument("--max-gh-workers", type=int, default=GITHUB_CHECKPOINT_SLOTS)
    ob.add_argument("--kaggle-slots", type=int, default=5)
    ob.add_argument("--kaggle-owner", default=DEFAULT_DATASET_OWNER)
    ob.add_argument("--enable-kaggle", action="store_true")
    ob.add_argument("--max-runtime-minutes", type=float, default=300.0)
    ob.add_argument("--poll-seconds", type=float, default=60.0)
    ob.set_defaults(func=cmd_orchestrate_backfill)

    bl = sub.add_parser("build-lakehouse")
    bl.add_argument("--raw-dir", required=True)
    bl.add_argument("--download-repo", default=None)
    bl.add_argument("--release-tag", default="checkpoints-v1")
    bl.add_argument("--checkpoint-dataset", default=None)
    bl.add_argument("--checkpoint-gh-slots", type=int, default=GITHUB_CHECKPOINT_SLOTS)
    bl.add_argument("--tasks-manifest", default=None)
    bl.add_argument("--discovery-json", required=True)
    bl.add_argument("--futures-json", required=True)
    bl.add_argument("--out-dir", required=True)
    bl.add_argument("--end-utc", default=None)
    bl.add_argument("--version-label", default="initial-backfill")
    bl.add_argument("--kaggle-owner", default=DEFAULT_DATASET_OWNER)
    bl.add_argument("--kaggle-slug", default=DEFAULT_DATASET_SLUG)
    bl.add_argument("--prev-manifest", default=None)
    bl.add_argument("--publish-kaggle", action="store_true")
    bl.add_argument("--private-dataset", action="store_true")
    bl.add_argument("--publish-journal-repo", default=None)
    bl.add_argument("--allow-unresolved-overflow", action="store_true")
    bl.add_argument("--state-dir", default=None)
    bl.set_defaults(func=cmd_build_lakehouse)

    inc = sub.add_parser("incremental-sync")
    inc.add_argument("--sync-state", required=True)
    inc.add_argument("--prev-manifest", required=True)
    inc.add_argument("--staging-dir", required=True)
    inc.add_argument("--kaggle-owner", default=DEFAULT_DATASET_OWNER)
    inc.add_argument("--kaggle-slug", default=DEFAULT_DATASET_SLUG)
    inc.add_argument("--private-dataset", action="store_true")
    inc.add_argument("--force", action="store_true")
    inc.add_argument("--skip-download", action="store_true")
    inc.add_argument("--dry-run", action="store_true")
    inc.add_argument("--publish-journal-repo", default=None)
    inc.add_argument("--checkpoint-dataset", default=None)
    inc.add_argument("--allow-unresolved-overflow", action="store_true")
    inc.add_argument("--allow-observation-corrections", action="store_true")
    inc.set_defaults(func=cmd_incremental_sync)

    vs = sub.add_parser("verify-staging")
    vs.add_argument("--staging-dir", required=True)
    vs.add_argument("--prev-manifest", default=None)
    vs.add_argument("--active-year", type=int, default=None)
    vs.set_defaults(func=cmd_verify_staging)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
