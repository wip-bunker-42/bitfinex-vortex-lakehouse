"""CLI entrypoints for discovery, backfill workers, orchestrator, lakehouse build, and sync."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
    download_checkpoint_assets,
    ensure_checkpoint_release,
    list_checkpoint_assets,
    read_completed_chunk_metadata,
    read_raw_chunk_parquet,
    sha256_file,
    upload_checkpoint_files,
    write_raw_chunk_parquet,
)
from bfx_lakehouse.chunks import (
    ChunkSpec,
    build_chunk_manifest,
    build_kaggle_batch,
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
    SeriesDiscovery,
    discover_all_series_starts,
    endpoint_path_for_series,
    fetch_futures_symbol_set,
)
from bfx_lakehouse.heartbeat import MINUTE_MS, build_exchange_heartbeat, covered_minutes_from_chunks
from bfx_lakehouse.http_client import BitfinexClient, BucketRateLimitedError, RotateIPSignal
from bfx_lakehouse.kaggle_ops import (
    DEFAULT_DATASET_OWNER,
    DEFAULT_DATASET_SLUG,
    build_kaggle_kernel_bundle,
    dataset_exists,
    download_dataset_files,
    download_kernel_output,
    get_kernel_status,
    publish_dataset_version,
    push_kernel,
    write_dataset_metadata,
)
from bfx_lakehouse.manifest import build_dataset_manifest, validate_zero_loss_upgrade
from bfx_lakehouse.pagination import (
    fetch_forward_candles_or_stats,
    fetch_funding_stats_reverse,
    fetch_liquidations_forward,
)
from bfx_lakehouse.vortex_io import (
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
        if name.endswith(".meta.json") and f"{name[:-10]}.parquet" in assets
    }


def _fetch_chunk_rows(client: BitfinexClient, chunk: ChunkSpec) -> tuple[list[list], int]:
    path = endpoint_path_for_series(chunk.endpoint_family, chunk.symbol, chunk.extra)
    if chunk.endpoint_family in {"candles", "stats1"}:
        rows = fetch_forward_candles_or_stats(
            client, chunk.bucket, path, chunk.start_ms, chunk.end_ms
        )
        return rows, 0
    if chunk.endpoint_family == "funding_stats":
        rows = fetch_funding_stats_reverse(client, path, chunk.start_ms, chunk.end_ms)
        return rows, 0
    if chunk.endpoint_family == "liquidations":
        res = fetch_liquidations_forward(client, chunk.start_ms, chunk.end_ms)
        return res.rows, res.ms_overflow_warnings
    raise ValueError(f"Unsupported endpoint_family: {chunk.endpoint_family}")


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
) -> dict:
    """Fetch chunks dynamically, checkpointing each immediately, rotating IP on multi-429."""
    done = completed_ids if completed_ids is not None else set()
    leased = leased_ids if leased_ids is not None else set()
    started = time.monotonic()
    local_completed: list[str] = []
    outcome = "done"

    with BitfinexClient() as client:
        while (time.monotonic() - started) < max_minutes * 60.0:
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

            try:
                rows, overflow = _fetch_chunk_rows(client, chunk)
                pq_path, meta_path = write_raw_chunk_parquet(chunk, rows, out_dir, overflow)
                if release_repo:
                    upload_checkpoint_files(
                        release_repo, release_tag, [pq_path, meta_path], chunk_id=chunk.chunk_id
                    )
                if lock:
                    with lock:
                        done.add(chunk.chunk_id)
                        leased.discard(chunk.chunk_id)
                else:
                    done.add(chunk.chunk_id)
                    leased.discard(chunk.chunk_id)
                local_completed.append(chunk.chunk_id)
            except BucketRateLimitedError:
                client.mark_bucket_blocked(chunk.bucket)
                if lock:
                    with lock:
                        leased.discard(chunk.chunk_id)
                else:
                    leased.discard(chunk.chunk_id)
            except RotateIPSignal:
                if lock:
                    with lock:
                        leased.discard(chunk.chunk_id)
                else:
                    leased.discard(chunk.chunk_id)
                outcome = "rotate_ip"
                break
            except Exception:
                if lock:
                    with lock:
                        leased.discard(chunk.chunk_id)
                else:
                    leased.discard(chunk.chunk_id)
                raise
        else:
            outcome = "time_limit"

    return {"outcome": outcome, "completed": local_completed}


def cmd_discover(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    end_ms = parse_utc_to_ms(args.end_utc) if args.end_utc else floor_completed_minute_ms()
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
    end_ms = parse_utc_to_ms(args.end_utc) if args.end_utc else floor_completed_minute_ms()
    chunks = build_chunk_manifest(discoveries, end_ms=end_ms)
    payload = {
        "end_ms": end_ms,
        "chunk_count": len(chunks),
        "chunks": [c.to_dict() for c in chunks],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def cmd_run_worker(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    all_chunks = [ChunkSpec.from_dict(c) for c in manifest["chunks"]]
    if args.chunk_ids:
        wanted = {x.strip() for x in args.chunk_ids.split(",") if x.strip()}
        chunks = [c for c in all_chunks if c.chunk_id in wanted]
    else:
        chunks = all_chunks

    completed_ids: set[str] = set()
    if args.release_repo:
        assets = list_checkpoint_assets(args.release_repo, args.release_tag)
        completed_ids = _completed_ids_from_assets(assets)

    res = _run_worker_loop(
        chunks=chunks,
        out_dir=Path(args.out_dir),
        release_repo=args.release_repo,
        release_tag=args.release_tag,
        max_minutes=args.max_minutes,
        completed_ids=completed_ids,
    )
    (Path(args.out_dir) / "worker_result.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )


def _active_gh_worker_runs(repo: str, workflow_name: str = "backfill-worker.yml") -> int | None:
    proc = subprocess.run(
        [
            "gh",
            "run",
            "list",
            "-R",
            repo,
            "--workflow",
            workflow_name,
            "--json",
            "status",
            "-L",
            "50",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        runs = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return sum(1 for r in runs if r.get("status") in {"queued", "in_progress", "waiting"})


def _dispatch_gh_worker(repo: str, chunk_ids: list[str], release_tag: str) -> None:
    subprocess.run(
        [
            "gh",
            "workflow",
            "run",
            "backfill-worker.yml",
            "-R",
            repo,
            "-f",
            f"chunk_ids={','.join(chunk_ids)}",
            "-f",
            f"release_tag={release_tag}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _harvest_kaggle_slot(
    repo: str,
    release_tag: str,
    kaggle_owner: str,
    slot: int,
    work_dir: Path,
    completed_ids: set[str],
    lock: threading.Lock,
) -> bool:
    """Download completed chunks from a finished Kaggle slot and upload them to checkpoints-v1."""
    kref = f"{kaggle_owner}/bfx-vortex-worker-{slot}"
    k_out = work_dir / f"kaggle_out_{slot}"
    k_out.mkdir(parents=True, exist_ok=True)
    for f in k_out.glob("*"):
        f.unlink()
    try:
        download_kernel_output(kref, k_out)
        metas = read_completed_chunk_metadata(k_out)
        uploaded_cids: list[str] = []
        for cid, meta in metas.items():
            pq_f = k_out / f"{cid}.parquet"
            meta_f = k_out / f"{cid}.meta.json"
            if pq_f.exists() and sha256_file(pq_f) == meta["sha256"]:
                upload_checkpoint_files(repo, release_tag, [pq_f, meta_f], chunk_id=cid)
                uploaded_cids.append(cid)
        if uploaded_cids:
            with lock:
                completed_ids.update(uploaded_cids)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Failed harvesting Kaggle slot {slot}: {exc}", file=sys.stderr)
        return False


def cmd_orchestrate_backfill(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks = [ChunkSpec.from_dict(c) for c in manifest["chunks"]]
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    ensure_checkpoint_release(args.repo, args.release_tag)
    upload_checkpoint_files(args.repo, args.release_tag, [manifest_path])

    assets = list_checkpoint_assets(args.repo, args.release_tag)
    completed_ids = _completed_ids_from_assets(assets)
    leases: dict[str, tuple[float, list[str]]] = {}  # owner_key -> (expires_monotonic, chunk_ids)
    lock = threading.Lock()
    started = time.monotonic()
    deadline = started + args.max_runtime_minutes * 60.0

    # Recover any Kaggle slots left active from a prior orchestrator cycle before pushing new runs
    kaggle_active: dict[int, list[str]] = {}
    slots_state_file = work_dir / "kaggle_slots_state.json"
    try:
        download_checkpoint_assets(
            args.repo, args.release_tag, work_dir, pattern="kaggle_slots_state.json"
        )
        if slots_state_file.exists():
            saved = json.loads(slots_state_file.read_text(encoding="utf-8"))
            for slot_str, cids in saved.items():
                slot_num = int(slot_str)
                kaggle_active[slot_num] = list(cids)
                leases[f"kaggle_{slot_num}"] = (time.monotonic() + 2100.0, list(cids))
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Could not load saved kaggle_slots_state.json: {exc}", file=sys.stderr)

    # Local 20th GH runner worker thread running alongside 19 dispatched GH worker runners
    local_leased: set[str] = set()

    def _remote_leases_snapshot() -> set[str]:
        return {cid for _, cids in leases.values() for cid in cids}

    def _local_runner() -> None:
        while time.monotonic() < deadline - 120:
            with lock:
                leased_flat = _remote_leases_snapshot() | local_leased
                pending_any = any(
                    c.chunk_id not in completed_ids and c.chunk_id not in leased_flat
                    for c in chunks
                )
            if not pending_any:
                break
            res = _run_worker_loop(
                chunks=chunks,
                out_dir=work_dir / "local_worker",
                release_repo=args.repo,
                release_tag=args.release_tag,
                max_minutes=min(20.0, max(1.0, (deadline - time.monotonic()) / 60.0 - 2.0)),
                completed_ids=completed_ids,
                leased_ids=local_leased,
                lock=lock,
                extra_leased_fn=_remote_leases_snapshot,
            )
            if res.get("outcome") == "rotate_ip":
                break

    local_thread = threading.Thread(target=_local_runner, daemon=True)
    local_thread.start()

    gh_counter = 0

    while time.monotonic() < deadline:
        now_mono = time.monotonic()
        assets = list_checkpoint_assets(args.repo, args.release_tag)
        remote_done = _completed_ids_from_assets(assets)
        with lock:
            completed_ids.update(remote_done)
            expired = [k for k, (exp, _) in leases.items() if now_mono > exp]
            for k in expired:
                leases.pop(k, None)
            for k in list(leases):
                _, cids = leases[k]
                if all(cid in completed_ids for cid in cids):
                    leases.pop(k, None)

            if len(completed_ids) >= len(chunks):
                break

        # Poll & re-dispatch Kaggle slots
        if args.enable_kaggle:
            for slot in range(1, args.kaggle_slots + 1):
                kref = f"{args.kaggle_owner}/bfx-vortex-worker-{slot}"
                if slot in kaggle_active:
                    try:
                        st = get_kernel_status(kref)
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[warn] Kaggle status check failed for slot {slot}: {exc}",
                            file=sys.stderr,
                        )
                        continue
                    if "running" in st or "queued" in st:
                        continue
                    _harvest_kaggle_slot(
                        args.repo,
                        args.release_tag,
                        args.kaggle_owner,
                        slot,
                        work_dir,
                        completed_ids,
                        lock,
                    )
                    with lock:
                        leases.pop(f"kaggle_{slot}", None)
                    kaggle_active.pop(slot, None)

                with lock:
                    leased_flat = _remote_leases_snapshot() | local_leased
                    batch = build_kaggle_batch(chunks, completed_ids, leased_flat, 18.0)
                    if batch:
                        batch_ids = [c.chunk_id for c in batch]
                        leases[f"kaggle_{slot}"] = (time.monotonic() + 2100.0, batch_ids)
                        kaggle_active[slot] = batch_ids
                if batch:
                    try:
                        bundle = build_kaggle_kernel_bundle(
                            slot, batch, work_dir, owner=args.kaggle_owner
                        )
                        push_kernel(bundle, timeout_seconds=1800)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[warn] Kaggle push failed for slot {slot}: {exc}", file=sys.stderr)
                        with lock:
                            leases.pop(f"kaggle_{slot}", None)
                        kaggle_active.pop(slot, None)

        # Fill GH worker slots (up to max_gh_workers = 19)
        active_gh = _active_gh_worker_runs(args.repo)
        if active_gh == 0:
            with lock:
                for k in [key for key in leases if key.startswith("gh_")]:
                    leases.pop(k, None)
        if active_gh is not None:
            needed_gh = max(0, args.max_gh_workers - active_gh)
            for _ in range(needed_gh):
                with lock:
                    leased_flat = _remote_leases_snapshot() | local_leased
                    batch = build_kaggle_batch(chunks, completed_ids, leased_flat, 20.0)
                    if not batch:
                        break
                    gh_counter += 1
                    b_ids = [c.chunk_id for c in batch]
                    leases[f"gh_{gh_counter}"] = (time.monotonic() + 2100.0, b_ids)
                try:
                    _dispatch_gh_worker(args.repo, b_ids, args.release_tag)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] Failed dispatching GH worker: {exc}", file=sys.stderr)
                    with lock:
                        leases.pop(f"gh_{gh_counter}", None)
                    break

        time.sleep(25.0)

    # Drain active Kaggle slots up to 12 minutes before exiting to avoid orphaning finished chunks
    drain_until = time.monotonic() + 720.0
    while args.enable_kaggle and kaggle_active and time.monotonic() < drain_until:
        for slot in list(kaggle_active):
            kref = f"{args.kaggle_owner}/bfx-vortex-worker-{slot}"
            try:
                st = get_kernel_status(kref)
            except Exception:  # noqa: BLE001
                continue
            if "running" in st or "queued" in st:
                continue
            _harvest_kaggle_slot(
                args.repo,
                args.release_tag,
                args.kaggle_owner,
                slot,
                work_dir,
                completed_ids,
                lock,
            )
            kaggle_active.pop(slot, None)
        if kaggle_active:
            time.sleep(20.0)

    slots_state_file.write_text(
        json.dumps({str(k): v for k, v in kaggle_active.items()}, indent=2),
        encoding="utf-8",
    )
    try:
        upload_checkpoint_files(args.repo, args.release_tag, [slots_state_file])
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Failed saving kaggle_slots_state.json: {exc}", file=sys.stderr)

    local_thread.join(timeout=30.0)
    is_complete = len(completed_ids) >= len(chunks)
    status = {
        "complete": is_complete,
        "completed_chunks": len(completed_ids),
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
        "- `data/liquidations/{year}.vortex`: Spot/margin liquidations (no `F0` futures), "
        "retaining full lifecycle events (`is_target_pair` boolean).\n"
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


def cmd_build_lakehouse(args: argparse.Namespace) -> None:
    raw_dir = Path(args.raw_dir)
    if args.download_repo:
        download_checkpoint_assets(args.download_repo, args.release_tag, raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    end_ms = parse_utc_to_ms(args.end_utc) if args.end_utc else floor_completed_minute_ms()

    metas = read_completed_chunk_metadata(raw_dir)
    if args.tasks_manifest:
        tm = json.loads(Path(args.tasks_manifest).read_text(encoding="utf-8"))
        expected_ids = [c["chunk_id"] for c in tm.get("chunks", [])]
        missing = [
            cid
            for cid in expected_ids
            if cid not in metas or not (raw_dir / f"{cid}.parquet").exists()
        ]
        if missing:
            raise RuntimeError(
                f"Missing incomplete chunks ({len(missing)}): {missing[:10]}"
            )

    meta_list = list(metas.values())
    chunk_index = _index_chunk_files_by_series(metas, raw_dir)

    futures_symbols = set(json.loads(Path(args.futures_json).read_text(encoding="utf-8")))
    discoveries_raw = json.loads(Path(args.discovery_json).read_text(encoding="utf-8"))
    discoveries = {k: SeriesDiscovery.from_dict(v) for k, v in discoveries_raw.items()}

    # Step 1: Load ONLY the 9 heartbeat series to build exchange_heartbeat_1m, then discard rows
    hb_candles = {
        sym: {int(r[0]) for r in _load_series_rows(chunk_index, f"ohlcv:{sym}")}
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
        hb_stats1[key] = {int(r[0]) for r in _load_series_rows(chunk_index, sid)}

    hb_table = build_exchange_heartbeat(START_2021_MS, end_ms, hb_candles, hb_stats1)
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
            covered_minutes_from_chunks(meta_list, sid),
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
                covered_minutes_from_chunks(meta_list, sid),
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

    liq_rows = _load_series_rows(chunk_index, "liquidations:global")
    liq_res = clean_liquidations(
        liq_rows,
        futures_symbols=futures_symbols,
        target_symbols=TARGET_PAIR_SYMBOLS,
    )
    del liq_rows
    _merge_anom(liq_res.anomalies)
    _write_partitioned_table(liq_res.table, out_dir / "data" / "liquidations")

    write_dataset_metadata(out_dir, owner=args.kaggle_owner, slug=args.kaggle_slug)
    manifest = build_dataset_manifest(out_dir, end_ms, args.version_label, anomalies=anomalies)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(_generate_dataset_readme(manifest), encoding="utf-8")

    if args.prev_manifest and Path(args.prev_manifest).exists():
        prev = json.loads(Path(args.prev_manifest).read_text(encoding="utf-8"))
        errs = validate_zero_loss_upgrade(prev, manifest, out_dir)
        if errs:
            raise RuntimeError("Pre-publish zero-loss check failed:\n" + "\n".join(errs))

    if args.publish_kaggle:
        ds_ref = f"{args.kaggle_owner}/{args.kaggle_slug}"
        create_new = not dataset_exists(ds_ref)
        publish_dataset_version(
            out_dir,
            message=f"Publish {args.version_label} through {end_ms}",
            create_if_missing=create_new,
        )
        if args.state_dir:
            sdir = Path(args.state_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            (sdir / "sync_state.json").write_text(
                json.dumps(
                    {
                        "last_successful_sync_ms": end_ms,
                        "last_successful_sync_utc": dt.datetime.fromtimestamp(
                            end_ms / 1000, dt.UTC
                        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "last_version_label": args.version_label,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )


def _splice_year_tables(
    existing_path: Path,
    new_table: pa.Table,
    overlap_start_ms: int,
) -> pa.Table:
    """Preserve existing year prefix strictly < overlap_start_ms and append new_table."""
    if not existing_path.exists():
        return new_table
    old_tbl = read_vortex_table(existing_path)
    if old_tbl.num_rows == 0:
        return new_table
    ts_old = pc.cast(old_tbl["ts_utc"], pa.int64())
    prefix = old_tbl.filter(pc.less(ts_old, overlap_start_ms))
    if prefix.schema != new_table.schema:
        prefix = prefix.cast(new_table.schema)
    if new_table.num_rows == 0:
        return prefix
    ts_new = pc.cast(new_table["ts_utc"], pa.int64())
    suffix = new_table.filter(pc.greater_equal(ts_new, overlap_start_ms))
    return pa.concat_tables([prefix, suffix])


def _last_non_null_close_in_file(existing_path: Path, before_ms: int) -> float | None:
    if not existing_path.exists():
        return None
    tbl = read_vortex_table(existing_path, columns=["ts_utc", "close"])
    if tbl.num_rows == 0:
        return None
    ts_int = pc.cast(tbl["ts_utc"], pa.int64())
    filtered = tbl.filter(pc.less(ts_int, before_ms))
    closes = [c for c in filtered["close"].to_pylist() if c is not None]
    return float(closes[-1]) if closes else None


def _seed_prev_close(base_dir: Path, start_year: int, before_ms: int) -> float | None:
    """Look back across current and prior year partitions down to 2021 for last valid close."""
    for yr in range(start_year, 2020, -1):
        val = _last_non_null_close_in_file(base_dir / f"{yr}.vortex", before_ms)
        if val is not None:
            return val
    return None


SYNC_INTERVAL_MS = 10 * 86_400_000
SYNC_JITTER_SLACK_MS = 2 * 3_600_000


def cmd_incremental_sync(args: argparse.Namespace) -> None:
    state_path = Path(args.sync_state)
    prev_manifest_path = Path(args.prev_manifest)
    sync_state = json.loads(state_path.read_text(encoding="utf-8"))
    prev_manifest = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
    if not prev_manifest.get("files"):
        print("Baseline manifest is empty; run initial backfill before incremental sync.")
        return

    now_ms = floor_completed_minute_ms()
    last_sync_ms = int(sync_state.get("last_successful_sync_ms") or 0)
    if (
        not args.force
        and last_sync_ms > 0
        and (now_ms - last_sync_ms) < (SYNC_INTERVAL_MS - SYNC_JITTER_SLACK_MS)
    ):
        print("Skipping sync: < 10 days since last successful sync.")
        return

    staging_dir = Path(args.staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    dataset_ref = f"{args.kaggle_owner}/{args.kaggle_slug}"

    if dataset_exists(dataset_ref) and not args.skip_download:
        download_dataset_files(dataset_ref, staging_dir)

    # Verify SHA256 of ALL downloaded files against baseline manifest before modifying anything
    pre_errs = validate_zero_loss_upgrade(
        prev_manifest,
        build_dataset_manifest(staging_dir, now_ms, "baseline-check"),
        staging_dir,
        active_year=9999,
    )
    if pre_errs:
        raise RuntimeError("Existing dataset baseline failed verification:\n" + "\n".join(pre_errs))

    prev_end_ms = int(prev_manifest.get("target_end_ms") or START_2021_MS)
    overlap_start_ms = max(START_2021_MS, ((prev_end_ms - 3_600_000) // MINUTE_MS) * MINUTE_MS)
    if overlap_start_ms >= now_ms:
        print("Already up to date.")
        return

    # Extra 60s slack for funding_stats so :04:45Z snapshots snapping to :05:00Z are captured
    fstats_start_ms = max(START_2021_MS, overlap_start_ms - MINUTE_MS)

    # Fetch delta concurrently across the 3 independent rate buckets (candles, stats_group, liqs)
    delta_rows: dict[str, list[list]] = {}
    delta_lock = threading.Lock()
    futures_symbols: set[str] = set()

    def _fetch_group(tasks: list[tuple[str, str, str, tuple[str, str]]]) -> None:
        with BitfinexClient() as client:
            for sid, fam, bucket, sym_extra in tasks:
                sym, extra = sym_extra
                path = endpoint_path_for_series(fam, sym, extra)
                if fam in {"candles", "stats1"}:
                    rows = fetch_forward_candles_or_stats(
                        client, bucket, path, overlap_start_ms, now_ms + 1
                    )
                elif fam == "funding_stats":
                    rows = fetch_funding_stats_reverse(client, path, fstats_start_ms, now_ms + 1)
                else:
                    rows = fetch_liquidations_forward(client, overlap_start_ms, now_ms + 1).rows
                with delta_lock:
                    delta_rows[sid] = rows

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

    with BitfinexClient() as conf_client:
        futures_symbols = fetch_futures_symbol_set(conf_client)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(_fetch_group, candle_tasks),
            pool.submit(_fetch_group, stats_tasks),
            pool.submit(_fetch_group, liq_tasks),
        ]
        for fut in futs:
            fut.result()

    # Build delta heartbeat and splice active years
    hb_candles = {
        sym: {int(r[0]) for r in delta_rows[f"ohlcv:{sym}"]} for sym in HEARTBEAT_CANDLE_SYMBOLS
    }
    hb_stats1 = {}
    for key in HEARTBEAT_STATS1_KEYS:
        if key.startswith("pos.size:1m:"):
            _, _, sym, side = key.split(":")
            sid = f"pos:{sym}:{side}"
        else:
            metric, _, fc = key.split(":")
            sid = f"fmetric:{fc}:{metric}"
        hb_stats1[key] = {int(r[0]) for r in delta_rows[sid]}

    hb_delta = build_exchange_heartbeat(overlap_start_ms, now_ms, hb_candles, hb_stats1)
    for yr, sub in partition_table_by_year(hb_delta).items():
        target = staging_dir / "data" / "exchange_heartbeat_1m" / f"{yr}.vortex"
        write_vortex_compact(_splice_year_tables(target, sub, overlap_start_ms), target)

    hb_ts = pc.cast(hb_delta["ts_utc"], pa.int64()).to_pylist()
    hb_alive = hb_delta["exchange_alive"].to_pylist()
    alive_set = {ts for ts, a in zip(hb_ts, hb_alive, strict=True) if a}
    delta_cov = [(overlap_start_ms, now_ms + 1)]
    fstats_cov = [(fstats_start_ms, now_ms + 1)]

    def _splice_partitioned(table: pa.Table, base_dir: Path) -> None:
        for yr, sub in partition_table_by_year(table).items():
            target = base_dir / f"{yr}.vortex"
            write_vortex_compact(_splice_year_tables(target, sub, overlap_start_ms), target)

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
        _splice_partitioned(res.table, base)

        if pair.margin_eligible:
            pres = clean_positions_1m(
                delta_rows[f"pos:{pair.symbol}:long"],
                delta_rows[f"pos:{pair.symbol}:short"],
                now_ms,
                delta_cov,
                delta_cov,
                start_ms=overlap_start_ms,
            )
            _merge_anom(pres.anomalies)
            _splice_partitioned(pres.table, staging_dir / "data" / "positions_1m" / pair.slug)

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
            _splice_partitioned(fres.table, base)

        fmres = clean_funding_metrics_1m(
            delta_rows[f"fmetric:{fc}:funding.size"],
            delta_rows[f"fmetric:{fc}:credits.size"],
            now_ms,
            delta_cov,
            delta_cov,
            start_ms=overlap_start_ms,
        )
        _merge_anom(fmres.anomalies)
        _splice_partitioned(fmres.table, staging_dir / "data" / "funding_metrics_1m" / fc)

        hres = clean_funding_stats_1h(
            delta_rows[f"funding_stats:{fc}"],
            now_ms,
            fstats_cov,
            start_ms=overlap_start_ms,
        )
        _merge_anom(hres.anomalies)
        _splice_partitioned(hres.table, staging_dir / "data" / "funding_stats_1h" / fc)

    for fc, pair_sym in PAIR_CREDITS_COMBINATIONS:
        cres = clean_pair_credits_1m(
            delta_rows[f"fcred:{fc}:{pair_sym}"], overlap_start_ms, now_ms, delta_cov
        )
        _merge_anom(cres.anomalies)
        _splice_partitioned(
            cres.table,
            staging_dir / "data" / "funding_pair_credits_1m" / fc / symbol_to_slug(pair_sym),
        )

    liq_res = clean_liquidations(
        delta_rows["liquidations:global"],
        futures_symbols=futures_symbols,
        target_symbols=TARGET_PAIR_SYMBOLS,
    )
    _merge_anom(liq_res.anomalies)
    for yr, sub in partition_table_by_year(liq_res.table).items():
        target = staging_dir / "data" / "liquidations" / f"{yr}.vortex"
        merged_liq = _splice_year_tables(target, sub, overlap_start_ms)
        write_vortex_compact(merged_liq, target)

    active_yr = dt.datetime.fromtimestamp(overlap_start_ms / 1000, dt.UTC).year
    version_label = dt.datetime.fromtimestamp(now_ms / 1000, dt.UTC).strftime("sync-%Y-%m-%d")
    write_dataset_metadata(staging_dir, owner=args.kaggle_owner, slug=args.kaggle_slug)
    new_manifest = build_dataset_manifest(staging_dir, now_ms, version_label, anomalies=anomalies)
    (staging_dir / "manifest.json").write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    (staging_dir / "README.md").write_text(_generate_dataset_readme(new_manifest), encoding="utf-8")

    errs = validate_zero_loss_upgrade(
        prev_manifest, new_manifest, staging_dir, active_year=active_yr
    )
    if errs:
        raise RuntimeError("Zero-loss pre-publish gate blocked upload:\n" + "\n".join(errs))

    if not args.dry_run:
        publish_dataset_version(
            staging_dir,
            message=f"Incremental 10-day sync through {version_label}",
            create_if_missing=False,
        )
        prev_manifest_path.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
        sync_state["last_successful_sync_ms"] = now_ms
        sync_state["last_successful_sync_utc"] = dt.datetime.fromtimestamp(
            now_ms / 1000, dt.UTC
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        sync_state["last_version_label"] = version_label
        state_path.write_text(json.dumps(sync_state, indent=2), encoding="utf-8")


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
    pb.add_argument("--out", required=True)
    pb.set_defaults(func=cmd_plan_backfill)

    rw = sub.add_parser("run-worker")
    rw.add_argument("--manifest", required=True)
    rw.add_argument("--out-dir", required=True)
    rw.add_argument("--chunk-ids", default=None)
    rw.add_argument("--release-repo", default=None)
    rw.add_argument("--release-tag", default="checkpoints-v1")
    rw.add_argument("--max-minutes", type=float, default=25.0)
    rw.set_defaults(func=cmd_run_worker)

    ob = sub.add_parser("orchestrate-backfill")
    ob.add_argument("--repo", required=True)
    ob.add_argument("--manifest", required=True)
    ob.add_argument("--work-dir", required=True)
    ob.add_argument("--release-tag", default="checkpoints-v1")
    ob.add_argument("--max-gh-workers", type=int, default=19)
    ob.add_argument("--kaggle-slots", type=int, default=5)
    ob.add_argument("--kaggle-owner", default=DEFAULT_DATASET_OWNER)
    ob.add_argument("--enable-kaggle", action="store_true")
    ob.add_argument("--max-runtime-minutes", type=float, default=300.0)
    ob.set_defaults(func=cmd_orchestrate_backfill)

    bl = sub.add_parser("build-lakehouse")
    bl.add_argument("--raw-dir", required=True)
    bl.add_argument("--download-repo", default=None)
    bl.add_argument("--release-tag", default="checkpoints-v1")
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
    bl.add_argument("--state-dir", default=None)
    bl.set_defaults(func=cmd_build_lakehouse)

    inc = sub.add_parser("incremental-sync")
    inc.add_argument("--sync-state", required=True)
    inc.add_argument("--prev-manifest", required=True)
    inc.add_argument("--staging-dir", required=True)
    inc.add_argument("--kaggle-owner", default=DEFAULT_DATASET_OWNER)
    inc.add_argument("--kaggle-slug", default=DEFAULT_DATASET_SLUG)
    inc.add_argument("--force", action="store_true")
    inc.add_argument("--skip-download", action="store_true")
    inc.add_argument("--dry-run", action="store_true")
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
