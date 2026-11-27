# Bitfinex Vortex Lakehouse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a public GitHub repository (`wip-bunker-42/bitfinex-vortex-lakehouse`) and automated distributed data pipeline (20 GitHub Actions runners + 5 Kaggle CPU notebooks for backfill, plus a 10-day incremental sync with keepalive) that fetches, cleans, validates, and publishes Bitfinex spot/margin & funding history (`2021-01-01` -> live) in compact Vortex format to a public `CC-BY-NC-ND-4.0` Kaggle dataset (`aqwefijkl`).

**Architecture:** Modular Python package (`bfx_lakehouse`) separating Bitfinex rate-limited HTTP/pagination, live series start discovery, deterministic chunk scheduling with GitHub Release `checkpoints-v1` persistence, multi-signal exchange heartbeat outage detection, domain cleaners producing Arrow/Vortex compact yearly partitions, and a strict zero-loss pre-publish gate guarding Kaggle dataset versioning. Kaggle CPU workers execute short self-contained batches using pre-installed `requests`/`pyarrow` and return raw Parquet shards via `kaggle kernels output` to the GitHub orchestrator, while GitHub Actions workers upload chunks directly after every completed chunk and rotate IPs immediately on persistent 429 bans.

**Tech Stack:** Python `>=3.11`, `httpx`, `pyarrow`, `polars`, `vortex-data` (`VortexWriteOptions.compact()`), `kaggle` CLI (`>=2.0` with `KAGGLE_API_TOKEN`), `gh` CLI, `pytest`, `ruff`.

**Spec:** [2026-11-27-bitfinex-vortex-lakehouse-design.md](file:///C:/Users/abdullah/.gemini/antigravity/scratch/bitfinex-vortex-lakehouse/docs/superpowers/specs/2026-11-27-bitfinex-vortex-lakehouse-design.md)

---

## Global Constraints

- Repository must be public under GitHub organization `wip-bunker-42` (never under personal user account `aimansour`).
- Kaggle dataset must be public under owner `aqwefijkl` with license `CC-BY-NC-ND-4.0` and format `.vortex` (`VortexWriteOptions.compact()`).
- Store `KAGGLE_API_TOKEN` exclusively in GitHub Actions repository secrets; never inject GitHub write tokens into Kaggle worker notebooks.
- Cover `2021-01-01T00:00:00Z` through latest completed UTC minute/hour (or each series' discovered start timestamp if launched later, e.g., `tSOLUST` `2021-02-25`, `tSOLBTC` `2021-10-04`, `fSOL` `2021-05-31`, `a120:p2:p120` `2023-04-24`).
- `UDC/USDT` maps to Bitfinex symbol `tUDCUST` (spot-only: omit `pos.size` and `credits.size.sym`).
- `liquidations` excludes all derivatives/futures (`F0` / `conf/pub:list:pair:futures`), keeps all spot/margin symbols with `is_target_pair: bool`, and retains full lifecycle events (`is_match=0`, `is_match=1`, partial fills).
- Pagination must enforce `start < end` before any HTTP call, never stop on `0 < len(rows) < limit`, advance forward cursors by `+1 ms` (except `limit=500` liquidation ties on `max_ts > min_ts`), reverse-page `/v2/funding/stats` via `end` (`limit=250`), and handle `None` keys safely (`price_acquired`).
- Workers must never spin-sleep 5 minutes idle on persistent `429`: switch once to an independent endpoint bucket if healthy, else flush completed chunks and exit with `RotateIPSignal` so a fresh runner/notebook spins up with a fresh IP.
- Never fill exchange outages, skipped `stats1`/`funding_stats` ticks, or incomplete chunk intervals as zero-trade minutes (`bar_status=2`, `NULL`).
- 10-day incremental sync must verify & preserve all historical partitions before calling `kaggle datasets version -t -r skip` (never pass `-d`) and maintain repository commit activity under GitHub's 60-day schedule limit.

## Review Focus

- `start >= end` on boundary/duplicate cursor conditions causes Bitfinex `HTTP 500` if requested -> pinned by `Task 2` (`tests/test_pagination.py::test_stops_before_sending_when_start_gte_end`).
- Partial page (`0 < len(rows) < limit`) due to Bitfinex server filtering silently truncates history if used as termination signal -> pinned by `Task 2` (`tests/test_pagination.py::test_continues_past_partial_page_until_empty_or_end`).
- Full 500-row `liquidations` page splitting same-millisecond events across pages and containing `price_acquired=None` -> pinned by `Task 2` (`tests/test_pagination.py::test_liquidations_same_ms_boundary_overlap_and_none_price`) & `Task 5` (`tests/test_cleaner.py::test_liquidations_full_lifecycle_dedup_with_none_price`).
- Exchange outage (`exchange_alive == False`) or incomplete chunk interval falsely forward-filled as zero-volume trading minute -> pinned by `Task 4` (`tests/test_heartbeat.py::test_heartbeat_distinguishes_live_vs_outage`) & `Task 5` (`tests/test_cleaner.py::test_candle_outage_and_incomplete_chunk_stay_null_while_live_gap_ffills`).
- 10-day incremental Kaggle publish missing an earlier year file or shrinking observed row counts -> pinned by `Task 6` (`tests/test_manifest_gate.py::test_gate_blocks_missing_or_shrunk_historical_partitions`).

---

### Task 1: Project Scaffolding, Canonical Catalog & CI Setup

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\pyproject.toml`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\.gitignore`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\__init__.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\catalog.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_catalog.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\.github\workflows\ci.yml`

**Interfaces:**
- Produces in `bfx_lakehouse.catalog`:
  - `START_2021_MS: int` (`1609459200000`)
  - `TRADING_PAIRS: tuple[PairSpec, ...]` (12 pairs; `PairSpec(user_name, symbol, slug, base, quote, margin_eligible)`)
  - `FUNDING_CURRENCIES: tuple[str, ...]` (8 currencies: `fUSD, fUST, fBTC, fETH, fSOL, fXRP, fXAUT, fXMR`)
  - `FUNDING_AGGREGATIONS: tuple[FundingAggSpec, ...]` (`a30_p2_p30`, `a120_p2_p120`)
  - `PAIR_CREDITS_COMBINATIONS: tuple[tuple[str, str], ...]` (22 `(funding_currency, bfx_symbol)` tuples)
  - `HEARTBEAT_CANDLE_SYMBOLS: tuple[str, ...]` (`tBTCUSD, tETHUSD, tBTCUST, tETHUST, tXRPUSD`)
  - `RATE_LIMITS: dict[str, BucketRateSpec]` (`candles`: 26/min limit=10000; `stats1`: 12/min limit=10000; `funding_stats`: 12/min limit=250; `liquidations`: 2.6/min limit=500)
  - `symbol_to_slug(symbol: str) -> str`, `is_futures_symbol(symbol: str, futures_set: set[str] | None = None) -> bool`

- [ ] **Step 1: Write `pyproject.toml`, `.gitignore`, `.github/workflows/ci.yml`, and empty package `__init__.py`**
  Configure `requires-python = ">=3.11"`, dependencies (`httpx>=0.27`, `pyarrow>=17.0`, `polars>=1.9`, `vortex-data>=0.40`), optional dev dependencies (`pytest>=8.0`, `ruff>=0.6`), `setuptools` `src/` layout, and CI workflow running `ruff check` and `pytest`.

- [ ] **Step 2: Write failing test `tests/test_catalog.py`**
```python
from bfx_lakehouse.catalog import (
    FUNDING_AGGREGATIONS,
    FUNDING_CURRENCIES,
    PAIR_CREDITS_COMBINATIONS,
    RATE_LIMITS,
    START_2021_MS,
    TRADING_PAIRS,
    is_futures_symbol,
    symbol_to_slug,
)


def test_catalog_counts_and_spot_only_udcust() -> None:
    assert START_2021_MS == 1609459200000
    assert len(TRADING_PAIRS) == 12
    by_sym = {p.symbol: p for p in TRADING_PAIRS}
    assert "tUDCUST" in by_sym
    assert by_sym["tUDCUST"].margin_eligible is False
    assert sum(1 for p in TRADING_PAIRS if p.margin_eligible) == 11
    assert symbol_to_slug("tXAUT:UST") == "tXAUT_UST"
    assert len(FUNDING_CURRENCIES) == 8
    assert len(FUNDING_AGGREGATIONS) == 2
    assert len(PAIR_CREDITS_COMBINATIONS) == 22
    assert all(sym != "tUDCUST" for _, sym in PAIR_CREDITS_COMBINATIONS)


def test_is_futures_symbol_filters_f0_and_futures_set() -> None:
    assert is_futures_symbol("tBTCF0:USTF0") is True
    assert is_futures_symbol("tETHF0:BTCF0") is True
    assert is_futures_symbol("tBTCUSD") is False
    assert is_futures_symbol("tCUSTOM_DERIV", {"tCUSTOM_DERIV"}) is True
    assert RATE_LIMITS["liquidations"].max_limit == 500
    assert RATE_LIMITS["funding_stats"].max_limit == 250
```

- [ ] **Step 3: Run `pytest tests/test_catalog.py -v` to confirm it fails with `ModuleNotFoundError`**
  Install local editable package + dev deps (`python -m pip install -e ".[dev]"`), then run `pytest tests/test_catalog.py -v` and verify expected import failure.

- [ ] **Step 4: Implement `src/bfx_lakehouse/catalog.py`**
  Define frozen dataclasses `PairSpec`, `FundingAggSpec`, `BucketRateSpec`, all 12 pairs, 8 currencies, 22 `(fcur, sym)` pairs, rate-limit parameters, `symbol_to_slug`, and `is_futures_symbol`.

- [ ] **Step 5: Run tests & linter and initialize git commit**
  Run: `pytest tests/test_catalog.py -v && ruff check src tests`
  Expected: All tests PASS, 0 lint errors.
  Initialize git repo (`git init -b main`), commit Task 1 files (`git commit -m "feat: scaffold project and canonical Bitfinex catalog"`).

---

### Task 2: Bitfinex HTTP Client (Bucket Pacing & IP-Rotation) and Safe Paginator

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\http_client.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\pagination.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_http_client.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_pagination.py`

**Interfaces:**
- Produces in `bfx_lakehouse.http_client`:
  - `class BucketRateLimitedError(Exception)` (carries `bucket: str`, `status_code: int`, `payload: str`)
  - `class RotateIPSignal(Exception)` (raised when worker IP hits repeated/cross-bucket 429 so worker flushes and exits for fresh replacement)
  - `class BitfinexClient`:
    - `__init__(self, transport=None, rate_limits=RATE_LIMITS, clock=time.monotonic, sleeper=time.sleep, max_retries: int = 3)`
    - `get_json(self, bucket: str, path: str, params: dict[str, int | str] | None = None) -> list | dict`
    - `mark_bucket_blocked(self, bucket: str) -> None`
    - `is_bucket_blocked(self, bucket: str) -> bool`
- Produces in `bfx_lakehouse.pagination`:
  - `PageResult(rows: list[list], cursor_ms: int, ms_overflow_warnings: int)`
  - `fetch_forward_candles_or_stats(client: BitfinexClient, bucket: str, path: str, start_ms: int, end_ms: int, limit: int = 10000) -> list[list]`
  - `fetch_funding_stats_reverse(client: BitfinexClient, path: str, start_ms: int, end_ms: int, limit: int = 250) -> list[list]`
  - `fetch_liquidations_forward(client: BitfinexClient, start_ms: int, end_ms: int, limit: int = 500) -> PageResult`

- [ ] **Step 1: Write failing tests `tests/test_http_client.py` and `tests/test_pagination.py`**
```python
# tests/test_http_client.py
import httpx
import pytest
from bfx_lakehouse.http_client import BitfinexClient, BucketRateLimitedError, RotateIPSignal


def test_bucket_switch_then_rotate_ip_on_second_bucket_429() -> None:
    calls = []
    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(429, json=["error", 11010, "ratelimit: error"])

    client = BitfinexClient(transport=httpx.MockTransport(handler), sleeper=lambda _: None)
    with pytest.raises(BucketRateLimitedError):
        client.get_json("stats1", "/v2/stats1/pos.size:1m:tBTCUSD:long/hist", {"limit": 1})
    assert client.is_bucket_blocked("stats1") is True

    # Second distinct bucket also getting 429 triggers RotateIPSignal (IP-wide block)
    with pytest.raises(RotateIPSignal):
        client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist", {"limit": 1})


def test_retries_transient_5xx_then_succeeds() -> None:
    attempts = 0
    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=[[1609459200000, 1.0]])

    client = BitfinexClient(transport=httpx.MockTransport(handler), sleeper=lambda _: None)
    assert client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist") == [[1609459200000, 1.0]]
    assert attempts == 3
```
```python
# tests/test_pagination.py
from bfx_lakehouse.pagination import (
    fetch_forward_candles_or_stats,
    fetch_funding_stats_reverse,
    fetch_liquidations_forward,
)


class StubClient:
    def __init__(self, handler):
        self.handler = handler
        self.requests = []

    def get_json(self, bucket: str, path: str, params: dict | None = None):
        self.requests.append((bucket, path, dict(params or {})))
        return self.handler(bucket, path, params or {})


def test_stops_before_sending_when_start_gte_end() -> None:
    client = StubClient(lambda *_: [])
    assert fetch_forward_candles_or_stats(client, "candles", "/p", 1000, 1000) == []
    assert fetch_forward_candles_or_stats(client, "candles", "/p", 2000, 1000) == []
    assert client.requests == []


def test_continues_past_partial_page_until_empty_or_end() -> None:
    pages = [
        [[1000, 1.0], [2000, 2.0]],  # len=2 < limit=5 — MUST continue!
        [[5000, 5.0]],
        [],
    ]
    client = StubClient(lambda *_: pages.pop(0))
    rows = fetch_forward_candles_or_stats(client, "candles", "/p", 1000, 10000, limit=5)
    assert [r[0] for r in rows] == [1000, 2000, 5000]
    assert client.requests[1][2]["start"] == 2001
    assert client.requests[2][2]["start"] == 5001


def test_liquidations_same_ms_boundary_overlap_and_none_price() -> None:
    # Simulate limit=2: page 1 ends at ts=5000 with max_ts>min_ts -> next start MUST be 5000 (not 5001)
    # Page 2 returns another event at ts=5000 with price_acquired=None, then page 3 is empty.
    def handler(_b, _p, params):
        s = params["start"]
        if s == 1000:
            return [
                [["pos", 1, 4000, None, "tBTCUSD", 1.0, 30000.0, None, 0, 0, None, None]],
                [["pos", 2, 5000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, 29900.0]],
            ]
        if s == 5000:
            return [
                [["pos", 2, 5000, None, "tBTCUSD", 2.0, 30000.0, None, 1, 1, None, 29900.0]],
                [["pos", 3, 5000, None, "tETHUSD", -3.0, 1000.0, None, 0, 0, None, None]],
            ]
        return []

    client = StubClient(handler)
    res = fetch_liquidations_forward(client, 1000, 9000, limit=2)
    assert len(res.rows) == 4  # Raw fetched rows include overlap before cleaner deduplicates
    assert res.ms_overflow_warnings == 0
    assert client.requests[1][2]["start"] == 5000
    assert client.requests[2][2]["start"] == 5001


def test_funding_stats_reverse_end_pagination() -> None:
    # Descending timestamps; partial page does not stop early; stops on [] or next_end <= start_ms
    pages = [
        [[8000, None, None, 1e-6], [5000, None, None, 2e-6]],
        [[2000, None, None, 3e-6]],
        [],
    ]
    client = StubClient(lambda *_: pages.pop(0))
    rows = fetch_funding_stats_reverse(client, "/v2/funding/stats/fUSD/hist", 1500, 9000, limit=5)
    assert [r[0] for r in rows] == [8000, 5000, 2000]
    assert client.requests[1][2]["end"] == 4999
    assert client.requests[2][2]["end"] == 1999
```

- [ ] **Step 2: Run tests to verify failure**
  Run: `pytest tests/test_http_client.py tests/test_pagination.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `http_client.py` and `pagination.py`**
  - `BitfinexClient`: per-bucket token-bucket rate limiter (`requests_per_min` + jitter), immediate `BucketRateLimitedError` on first `429` (no retry-spam extending IP penalties!), sets bucket blocked; if any *different* bucket also gets `429` (or retry/caller already had a blocked bucket), raises `RotateIPSignal`; exponential backoff retries on `500/502/503/504` / network timeouts (up to `max_retries`).
  - `pagination.py`: implements `fetch_forward_candles_or_stats`, `fetch_funding_stats_reverse`, and `fetch_liquidations_forward` honoring all boundary invariants (`start < end`, `+1 ms` / `-1 ms` / `max_ts` tie overlap for `len==limit` liquidations, `ms_overflow` counter when `max_ts == min_ts` on full page).

- [ ] **Step 4: Run tests & lint and commit**
  Run: `pytest tests/test_http_client.py tests/test_pagination.py -v && ruff check src tests`
  Expected: PASS, 0 lint errors.
  Commit: `git commit -m "feat: add rate-limited Bitfinex HTTP client and safe paginators"`.

---

### Task 3: Discovery, Deterministic Chunk Queue & Checkpoint Persistence

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\discovery.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\chunks.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\checkpoint.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_chunks.py`

**Interfaces:**
- Produces in `bfx_lakehouse.discovery`:
  - `SeriesDiscovery(series_id: str, endpoint_family: str, bucket: str, symbol: str, extra: str, earliest_ms: int | None)`
  - `discover_all_series_starts(client: BitfinexClient, start_floor_ms: int = START_2021_MS, end_ms: int | None = None) -> dict[str, SeriesDiscovery]`
  - `fetch_futures_symbol_set(client: BitfinexClient) -> set[str]`
- Produces in `bfx_lakehouse.chunks`:
  - `ChunkSpec(chunk_id: str, series_id: str, endpoint_family: str, bucket: str, symbol: str, extra: str, start_ms: int, end_ms: int, priority: int)`
  - `build_chunk_manifest(discoveries: dict[str, SeriesDiscovery], end_ms: int, slice_days_by_family: dict[str, int] | None = None) -> list[ChunkSpec]`
  - `select_next_chunk(chunks: list[ChunkSpec], completed_ids: set[str], leased_ids: set[str], blocked_buckets: set[str]) -> ChunkSpec | None`
  - `build_kaggle_batch(chunks: list[ChunkSpec], completed_ids: set[str], leased_ids: set[str], max_estimated_minutes: float = 18.0) -> list[ChunkSpec]`
- Produces in `bfx_lakehouse.checkpoint`:
  - `write_raw_chunk_parquet(chunk: ChunkSpec, rows: list[list], out_dir: Path, ms_overflow_warnings: int = 0) -> tuple[Path, Path]` (writes `<chunk_id>.parquet` + `<chunk_id>.meta.json` with SHA256 & coverage bounds)
  - `read_completed_chunk_metadata(meta_dir: Path) -> dict[str, dict]`
  - `upload_checkpoint_asset(repo: str, tag: str, files: list[Path]) -> None` / `list_checkpoint_assets(repo: str, tag: str) -> set[str]` / `download_checkpoint_assets(repo: str, tag: str, dest_dir: Path, pattern: str | None = None) -> list[Path]` (using `gh release`)

- [ ] **Step 1: Write failing test `tests/test_chunks.py`**
```python
from pathlib import Path
from bfx_lakehouse.chunks import build_chunk_manifest, build_kaggle_batch, select_next_chunk
from bfx_lakehouse.checkpoint import read_completed_chunk_metadata, write_raw_chunk_parquet
from bfx_lakehouse.discovery import SeriesDiscovery


def test_chunk_priority_and_bucket_switching_and_kaggle_batch() -> None:
    discoveries = {
        "liquidations:global": SeriesDiscovery("liquidations:global", "liquidations", "liquidations", "global", "", 1609459200000),
        "ohlcv:tSOLBTC": SeriesDiscovery("ohlcv:tSOLBTC", "candles", "candles", "tSOLBTC", "", 1633348200000),
        "pos:tBTCUSD:long": SeriesDiscovery("pos:tBTCUSD:long", "stats1", "stats1", "tBTCUSD", "long", 1609459200000),
    }
    end_ms = 1609459200000 + 60 * 86400 * 1000  # 60 days into 2021 (tSOLBTC starts later -> 0 chunks!)
    chunks = build_chunk_manifest(discoveries, end_ms=end_ms)
    assert all(c.series_id != "ohlcv:tSOLBTC" for c in chunks)
    # Liquidations has highest priority (lowest priority int)
    first = select_next_chunk(chunks, completed_ids=set(), leased_ids=set(), blocked_buckets=set())
    assert first is not None and first.bucket == "liquidations"
    # When liquidations and stats1 are blocked on this IP, switches cleanly to another bucket if present
    switched = select_next_chunk(chunks, set(), set(), blocked_buckets={"liquidations"})
    assert switched is not None and switched.bucket == "stats1"
    batch = build_kaggle_batch(chunks, completed_ids=set(), leased_ids=set(), max_estimated_minutes=18.0)
    assert len(batch) >= 1


def test_raw_chunk_parquet_and_meta_roundtrip(tmp_path: Path) -> None:
    discoveries = {
        "ohlcv:tBTCUSD": SeriesDiscovery("ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 1609459200000),
    }
    chunk = build_chunk_manifest(discoveries, end_ms=1609459200000 + 86400_000)[0]
    pq_path, meta_path = write_raw_chunk_parquet(
        chunk,
        [[1609459200000, 29000.0, 29010.0, 29020.0, 28990.0, 12.5]],
        tmp_path,
    )
    assert pq_path.exists() and meta_path.exists()
    metas = read_completed_chunk_metadata(tmp_path)
    assert chunk.chunk_id in metas
    assert metas[chunk.chunk_id]["status"] == "COMPLETE"
    assert metas[chunk.chunk_id]["row_count"] == 1
```

- [ ] **Step 2: Run test to verify failure**
  Run: `pytest tests/test_chunks.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `discovery.py`, `chunks.py`, `checkpoint.py`**
  - `discovery.py`: probes `sort=1&start=START_2021_MS&limit=1` for candles & stats1; uses binary/coarse `end` search (`2021-01-01 .. end_ms`) for `funding/stats` (finding exact launch window for currencies like `fSOL`), and fetches `conf/pub:list:pair:futures`.
  - `chunks.py`: deterministic `[start_ms, end_ms)` slicing (e.g., 14 days for `liquidations`, 45 days for `stats1`, 90 days for `funding_stats`, 180 days for `candles` — keeping chunks small for frequent checkpointing), priority order (`liquidations` -> `stats1` -> `funding_stats` -> `candles`), cross-bucket selector, and Kaggle batch builder estimating API call count from slice size & rate limit.
  - `checkpoint.py`: serializes raw API rows cleanly into Arrow/Parquet + `.meta.json` (with SHA256 of `.parquet`, `status="COMPLETE"`, `row_count`, `min_ts`, `max_ts`, `ms_overflow_warnings`) and wraps `gh release upload` / `gh release view` / `gh release download`.

- [ ] **Step 4: Run tests & lint and commit**
  Run: `pytest tests/test_chunks.py -v && ruff check src tests`
  Expected: PASS, 0 lint errors.
  Commit: `git commit -m "feat: add discovery, chunk queue, and Parquet checkpointing"`.

---

### Task 4: Multi-Signal Exchange Heartbeat & Coverage Ledger

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\heartbeat.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_heartbeat.py`

**Interfaces:**
- Produces in `bfx_lakehouse.heartbeat`:
  - `build_exchange_heartbeat(start_ms: int, end_ms_inclusive: int, observed_candle_ts_by_sym: dict[str, set[int]], observed_stats1_ts_by_key: dict[str, set[int]]) -> pa.Table`
    (Columns: `ts_utc (timestamp[ms, tz=UTC])`, `exchange_alive (bool)`, `candle_signals (int8)`, `stats_signals (int8)`)
  - `covered_minutes_from_chunks(chunk_metas: list[dict], series_id: str) -> list[tuple[int, int]]` (merged `[start_ms, end_ms]` inclusive/half-open `COMPLETE` coverage intervals)
  - `is_minute_covered(ts_ms: int, intervals: list[tuple[int, int]]) -> bool` (binary search over sorted merged intervals)

- [ ] **Step 1: Write failing test `tests/test_heartbeat.py`**
```python
from bfx_lakehouse.heartbeat import build_exchange_heartbeat, covered_minutes_from_chunks, is_minute_covered


def test_heartbeat_distinguishes_live_vs_outage() -> None:
    t0 = 1609459200000
    t1 = t0 + 60_000  # Only fUSD stats1 alive -> exchange STILL alive!
    t2 = t0 + 120_000  # Zero candle & zero stats1 signals -> outage!
    hb = build_exchange_heartbeat(
        t0,
        t2,
        observed_candle_ts_by_sym={"tBTCUSD": {t0}},
        observed_stats1_ts_by_key={"funding.size:fUSD": {t1}},
    )
    alive = hb["exchange_alive"].to_pylist()
    assert alive == [True, True, False]


def test_coverage_intervals_only_accept_complete_chunks() -> None:
    metas = [
        {"series_id": "ohlcv:tBTCUSD", "status": "COMPLETE", "start_ms": 0, "end_ms": 120_000},
        {"series_id": "ohlcv:tBTCUSD", "status": "INCOMPLETE", "start_ms": 120_000, "end_ms": 240_000},
    ]
    ivs = covered_minutes_from_chunks(metas, "ohlcv:tBTCUSD")
    assert is_minute_covered(60_000, ivs) is True
    assert is_minute_covered(180_000, ivs) is False
```

- [ ] **Step 2: Run test to verify failure**
  Run: `pytest tests/test_heartbeat.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `heartbeat.py`**
  Build sorted UTC 1m Arrow table across `[start_ms, end_ms_inclusive]` counting active benchmark candle signals (`HEARTBEAT_CANDLE_SYMBOLS`) + `stats1` signals (`pos.size:tBTCUSD:long/short`, `funding.size:fUSD`, `credits.size:fUSD`), plus interval merging & binary-search coverage checking.

- [ ] **Step 4: Run tests & lint and commit**
  Run: `pytest tests/test_heartbeat.py -v && ruff check src tests`
  Expected: PASS, 0 lint errors.
  Commit: `git commit -m "feat: add multi-signal exchange heartbeat and chunk coverage ledger"`.

---

### Task 5: Domain Cleaners & Schema Normalizers

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\cleaner.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_cleaner.py`

**Interfaces:**
- Produces in `bfx_lakehouse.cleaner`:
  - `CleanResult(table: pa.Table, anomalies: dict[str, int])`
  - `clean_candles_1m(raw_rows: list[list], start_ms: int, end_ms_inclusive: int, alive_set: set[int], coverage_intervals: list[tuple[int, int]]) -> CleanResult`
  - `clean_pair_credits_1m(raw_rows: list[list], start_ms: int, end_ms_inclusive: int, alive_set: set[int], coverage_intervals: list[tuple[int, int]]) -> CleanResult`
  - `clean_positions_1m(long_rows: list[list], short_rows: list[list], end_ms_inclusive: int, long_coverage: list[tuple[int, int]], short_coverage: list[tuple[int, int]]) -> CleanResult`
  - `clean_funding_metrics_1m(funding_rows: list[list], credits_rows: list[list], end_ms_inclusive: int, funding_coverage: list[tuple[int, int]], credits_coverage: list[tuple[int, int]]) -> CleanResult`
  - `clean_funding_stats_1h(raw_rows: list[list], end_ms_inclusive: int, coverage_intervals: list[tuple[int, int]]) -> CleanResult`
  - `clean_liquidations(raw_rows: list[list], futures_symbols: set[str], target_symbols: set[str]) -> CleanResult`

- [ ] **Step 1: Write failing tests `tests/test_cleaner.py`**
  Cover ALL 5 review-focus edge cases owning `cleaner.py`:
  1. `test_candle_outage_and_incomplete_chunk_stay_null_while_live_gap_ffills`: verifies `[MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]` -> `open, high, low, close, volume`, OHLC clamp anomaly count, `t1` live+covered -> `bar_status=1, is_filled=True, volume=0.0, close=prev_close`, `t2` outage (`not in alive_set`) -> `bar_status=2, open=None, close=None, is_filled=False`, `t3` outside covered chunks -> `bar_status=2, open=None`.
  2. `test_dual_stream_positions_preserves_observed_side_when_sibling_missing_or_later`: `long` exists at `t0..t2`, `short` missing at `t1` -> `pos_long` preserved (`long_status=0`), `pos_short=None` (`short_status=2`), `long_short_ratio=None`.
  3. `test_funding_stats_1h_snaps_to_05_00_and_marks_missing_hours_null`: computes `frr_daily = frr_raw * 365`, `frr_apr = frr_raw * 365 * 365`, snaps `:05:12` within `±60s` preserving `source_ts_utc`, emits `row_status=2` with `NULL` values for skipped hour.
  4. `test_liquidations_full_lifecycle_dedup_with_none_price`: filters out `tBTCF0:USTF0`, retains all spot/margin symbols with `is_target_pair`, keeps both `is_match=0` and `is_match=1` for same `pos_id` & same `ts`, drops exact duplicate lifecycle events, handles `price_acquired=None` cleanly without `TypeError`.

- [ ] **Step 2: Run test to verify failure**
  Run: `pytest tests/test_cleaner.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/bfx_lakehouse/cleaner.py`**
  Use explicit PyArrow schemas (`timestamp[ms, tz=UTC]`, `float64`, `int64`, `int8`, `bool`, `string`) and shared helpers for deduplication, 1m/1h grid generation, outage vs zero-trade classification, and liquidation lifecycle normalization.

- [ ] **Step 4: Run tests & lint and commit**
  Run: `pytest tests/test_cleaner.py -v && ruff check src tests`
  Expected: PASS, 0 lint errors.
  Commit: `git commit -m "feat: implement domain cleaners, status encoding, and schemas"`.

---

### Task 6: Vortex Compact Writer, Manifest & Zero-Loss Pre-Publish Gate

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\vortex_io.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\manifest.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_vortex_io.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_manifest_gate.py`

**Interfaces:**
- Produces in `bfx_lakehouse.vortex_io`:
  - `write_vortex_compact(table: pa.Table, path: Path) -> Path` (atomic write via temp file -> verify `vx.open` -> rename)
  - `verify_vortex_file(path: Path, expected_columns: list[str] | None = None) -> int` (returns row count after full Arrow scan)
  - `partition_table_by_year(table: pa.Table, ts_col: str = "ts_utc") -> dict[int, pa.Table]`
- Produces in `bfx_lakehouse.manifest`:
  - `summarize_vortex_file(rel_path: str, abs_path: Path, table_kind: str) -> dict` (SHA256, `row_count`, `min_ts_ms`, `max_ts_ms`, `observed_counts: dict[str, int]`, `filled_rows`, `missing_source_rows`)
  - `build_dataset_manifest(dataset_root: Path, target_end_ms: int, version_label: str, anomalies: dict[str, int] | None = None) -> dict`
  - `validate_zero_loss_upgrade(prev_manifest: dict | None, new_manifest: dict, dataset_root: Path) -> list[str]` (returns error list; empty means safe to publish!)

- [ ] **Step 1: Write failing tests `tests/test_vortex_io.py` and `tests/test_manifest_gate.py`**
```python
# tests/test_vortex_io.py
from pathlib import Path
import pyarrow as pa
from bfx_lakehouse.vortex_io import partition_table_by_year, verify_vortex_file, write_vortex_compact


def test_vortex_compact_roundtrip_with_utc_timestamp_and_nulls(tmp_path: Path) -> None:
    tbl = pa.table({
        "ts_utc": pa.array([1609459200000, 1640995200000], type=pa.timestamp("ms", tz="UTC")),
        "val": pa.array([1.25, None], type=pa.float64()),
        "bar_status": pa.array([0, 2], type=pa.int8()),
    })
    parts = partition_table_by_year(tbl)
    assert set(parts.keys()) == {2021, 2022}
    out = write_vortex_compact(parts[2021], tmp_path / "2021.vortex")
    assert verify_vortex_file(out, ["ts_utc", "val", "bar_status"]) == 1
```
```python
# tests/test_manifest_gate.py
from pathlib import Path
import pyarrow as pa
from bfx_lakehouse.manifest import build_dataset_manifest, validate_zero_loss_upgrade
from bfx_lakehouse.vortex_io import write_vortex_compact


def test_gate_blocks_missing_or_shrunk_historical_partitions(tmp_path: Path) -> None:
    old_root = tmp_path / "old"
    t21 = pa.table({"ts_utc": pa.array([1609459200000], type=pa.timestamp("ms", tz="UTC")), "bar_status": pa.array([0], type=pa.int8())})
    t26 = pa.table({"ts_utc": pa.array([1767225600000], type=pa.timestamp("ms", tz="UTC")), "bar_status": pa.array([0], type=pa.int8())})
    write_vortex_compact(t21, old_root / "data/ohlcv_1m/tBTCUSD/2021.vortex")
    write_vortex_compact(t26, old_root / "data/ohlcv_1m/tBTCUSD/2026.vortex")
    prev = build_dataset_manifest(old_root, target_end_ms=1767225600000, version_label="v1")

    # New staging accidentally omits 2021.vortex -> gate MUST fail!
    new_root = tmp_path / "new"
    write_vortex_compact(t26, new_root / "data/ohlcv_1m/tBTCUSD/2026.vortex")
    nxt = build_dataset_manifest(new_root, target_end_ms=1767312000000, version_label="v2")
    errs = validate_zero_loss_upgrade(prev, nxt, new_root)
    assert any("2021.vortex" in e for e in errs)
```

- [ ] **Step 2: Run tests to verify failure**
  Run: `pytest tests/test_vortex_io.py tests/test_manifest_gate.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `vortex_io.py` and `manifest.py`**
  - `vortex_io.py`: uses `vortex.io.VortexWriteOptions.compact().write(table, str(tmp_path))`, immediately opens and scans with `vortex.open(str(tmp_path)).to_arrow()` before atomic replace.
  - `manifest.py`: computes SHA256, `min_ts_ms`, `max_ts_ms`, uniform `observed_counts` across whichever status columns exist in the table (`bar_status`, `row_status`, `long_status`, `short_status`, `funding_status`, `credits_status`, or `total_rows` for `liquidations` / `exchange_heartbeat_1m`), and validates:
    1) Every previous file is present in `new_manifest`.
    2) Immutable past-year files (`year < active_sync_year`) have identical SHA256.
    3) Active-year files satisfy `min_ts_ms <= prev_min_ts_ms` (or equal when non-empty), `max_ts_ms >= prev_max_ts_ms`, and every entry in `observed_counts >= prev`.
    4) Every file passes `verify_vortex_file`.

- [ ] **Step 4: Run tests & lint and commit**
  Run: `pytest tests/test_vortex_io.py tests/test_manifest_gate.py -v && ruff check src tests`
  Expected: PASS, 0 lint errors.
  Commit: `git commit -m "feat: add Vortex compact writer, manifest builder, and zero-loss gate"`.

---

### Task 7: Kaggle Operations, Self-Contained Kaggle Batch Worker & CLI Entrypoints

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\kaggle_ops.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\kaggle_worker\worker_template.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\src\bfx_lakehouse\cli.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\tests\test_kaggle_ops.py`

**Interfaces:**
- Produces in `bfx_lakehouse.kaggle_ops`:
  - `write_dataset_metadata(staging_dir: Path, owner: str = "aqwefijkl", slug: str = "bitfinex-spot-margin-funding-vortex", title: str = "...") -> Path` (`licenses: [{"name": "CC-BY-NC-ND-4.0"}]`)
  - `build_kaggle_kernel_bundle(slot_index: int, chunks: list[ChunkSpec], out_dir: Path, owner: str = "aqwefijkl") -> Path` (generates `kernel-metadata.json` with `enable_internet: true`, `enable_gpu: false`, `is_private: true` for temporary worker kernel `bfx-vortex-worker-{slot_index}` + embedded `chunks.json` + self-contained script)
  - `publish_dataset_version(staging_dir: Path, message: str, create_if_missing: bool = False) -> None` (always uses `-t -r skip`, never `-d`)
  - `push_kernel(bundle_dir: Path) -> None`, `get_kernel_status(kernel_ref: str) -> str`, `download_kernel_output(kernel_ref: str, dest_dir: Path) -> list[Path]`
- Produces in `bfx_lakehouse.cli`:
  - Subcommands: `discover`, `plan-backfill`, `run-worker`, `orchestrate-backfill`, `build-lakehouse`, `incremental-sync`, `verify-staging`

- [ ] **Step 1: Write failing test `tests/test_kaggle_ops.py`**
```python
import json
from pathlib import Path
from bfx_lakehouse.chunks import ChunkSpec
from bfx_lakehouse.kaggle_ops import build_kaggle_kernel_bundle, publish_dataset_version, write_dataset_metadata


def test_dataset_metadata_has_cc_by_nc_nd_and_no_delete_flag(tmp_path: Path, monkeypatch) -> None:
    meta_path = write_dataset_metadata(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["licenses"] == [{"name": "CC-BY-NC-ND-4.0"}]
    assert meta["id"].startswith("aqwefijkl/")

    recorded_cmds = []
    monkeypatch.setattr("bfx_lakehouse.kaggle_ops._run_cmd", lambda cmd: recorded_cmds.append(cmd))
    publish_dataset_version(tmp_path, message="sync 2026-11-27", create_if_missing=False)
    cmd = recorded_cmds[0]
    assert "-t" in cmd and "-r" in cmd and "skip" in cmd
    assert "-d" not in cmd and "--delete-old-versions" not in cmd


def test_kaggle_worker_bundle_has_internet_enabled_and_valid_python(tmp_path: Path) -> None:
    chunks = [ChunkSpec("c1", "ohlcv:tBTCUSD", "candles", "candles", "tBTCUSD", "", 1609459200000, 1609545600000, 3)]
    bundle = build_kaggle_kernel_bundle(slot_index=1, chunks=chunks, out_dir=tmp_path)
    kmeta = json.loads((bundle / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert kmeta["enable_internet"] is True
    assert kmeta["enable_gpu"] is False
    assert kmeta["id"] == "aqwefijkl/bfx-vortex-worker-1"
    script_src = (bundle / "worker.py").read_text(encoding="utf-8")
    compile(script_src, "worker.py", "exec")
    assert "GITHUB" not in script_src and "GH_TOKEN" not in script_src
```

- [ ] **Step 2: Run test to verify failure**
  Run: `pytest tests/test_kaggle_ops.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `kaggle_ops.py`, `kaggle_worker/worker_template.py`, and `cli.py`**
  - `worker_template.py`: self-contained Python 3.11 script (no external installs needed beyond preinstalled `requests` & `pyarrow`), embeds the exact pagination & multi-bucket/IP-rotation logic, saves `<chunk_id>.parquet` + `<chunk_id>.meta.json` directly into `/kaggle/working/`, and exits cleanly (`status=done` or `rotate_ip`) so the GitHub coordinator fetches outputs and launches a fresh run immediately.
  - `cli.py`: wires end-to-end subcommands cleanly, including `orchestrate-backfill` (maintains `tasks_manifest.json` + `checkpoints-v1` state, keeps up to 20 GH worker jobs + 5 Kaggle slots fed dynamically, re-dispatches fresh replacements as each finishes or returns `rotate_ip`) and `incremental-sync` (downloads previous dataset, fetches `[last_ts - 60m, floor_utc_min - 60s]`, rebuilds affected year(s), enforces `validate_zero_loss_upgrade`, publishes Kaggle version, writes updated `state/manifest.json` & `state/sync_state.json`).

- [ ] **Step 4: Run tests & lint and commit**
  Run: `pytest -v && ruff check src tests kaggle_worker`
  Expected: All unit tests PASS, 0 lint errors.
  Commit: `git commit -m "feat: add Kaggle operations, self-contained Kaggle worker, and CLI"`.

---

### Task 8: GitHub Actions Workflows, Documentation, Repo Bootstrap & Smoke Verification

**Files:**
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\README.md`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\examples\quickstart_vortex.py`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\state\sync_state.json`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\state\manifest.json`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\.github\workflows\backfill-orchestrator.yml`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\.github\workflows\backfill-worker.yml`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\.github\workflows\incremental-sync.yml`
- Create: `C:\Users\abdullah\.gemini\antigravity\scratch\bitfinex-vortex-lakehouse\.github\workflows\keepalive.yml`

**Interfaces:**
- Workflows consume `bfx-lakehouse` CLI subcommands and repository secret `KAGGLE_API_TOKEN` plus GitHub `GITHUB_TOKEN` (with `contents: write` / `actions: write` permissions).

- [ ] **Step 1: Write `README.md`, `examples/quickstart_vortex.py`, initial `state/sync_state.json` & `state/manifest.json`, and all 4 workflows**
  - `backfill-orchestrator.yml`: `workflow_dispatch` (accepts `start_utc`, `end_utc`, `enable_kaggle: true`); generates `tasks_manifest.json` if needed, runs dynamic coordinator loop (`19` dispatched `backfill-worker.yml` jobs + the orchestrator runner's own worker thread = exact `20` GitHub concurrent jobs cap + `5` Kaggle CPU slots `bfx-vortex-worker-1..5` = `25` active IPs), auto-re-triggers itself smoothly before GitHub's 6h cap if backfill isn't finished yet, and triggers final `build-lakehouse` + Kaggle dataset publish + initial `state/` commit when 100% chunks are `COMPLETE`!
  - `backfill-worker.yml`: `workflow_dispatch` taking `(batch_chunks_json, release_tag)`; claims/runs chunks using `bfx-lakehouse run-worker`, uploads each chunk immediately on completion to `checkpoints-v1`, exits cleanly on completion or `RotateIPSignal`.
  - `incremental-sync.yml`: `schedule: [{cron: "0 2 */2 * *"}]` + `workflow_dispatch`; frees unused runner disk space (`maximize-build-space` / rm dotnet+android+ghc), checks `now - last_successful_sync_utc >= 10 days` (unless `force=true`), runs `bfx-lakehouse incremental-sync` (parallelized across endpoints/runners if needed), verifies zero-loss gate, pushes new Kaggle dataset version (`CC-BY-NC-ND-4.0`), and commits updated `state/sync_state.json` & `state/manifest.json` back to `main` (preserving history & resetting 60-day schedule timer!).
  - `keepalive.yml`: `schedule: [{cron: "0 0 1 * *"}]` + `workflow_dispatch`; safety fallback checking git commit age (`>= 45 days`) and pushing a lightweight `state/keepalive.txt` commit only if no sync commit ran recently.

- [ ] **Step 2: Run full local verification suite**
  Run: `pytest -v && ruff check src tests kaggle_worker examples`
  Expected: All tests PASS, 0 lint errors.

- [ ] **Step 3: Create public repository under `wip-bunker-42`, set `KAGGLE_API_TOKEN` secret, push `main`, and verify CI workflow**
  - Run: `gh repo create wip-bunker-42/bitfinex-vortex-lakehouse --public --source=. --remote=origin --push`
  - Read token silently from `%USERPROFILE%\.kaggle\access_token` (or env `KAGGLE_API_TOKEN`) directly into `gh secret set KAGGLE_API_TOKEN -R wip-bunker-42/bitfinex-vortex-lakehouse` without printing secret value to stdout/logs.
  - Create initial `checkpoints-v1` release tag (`gh release create checkpoints-v1 --prerelease --notes "Rolling backfill checkpoints"`).
  - Verify CI workflow passes cleanly on GitHub Actions (`gh run watch`).

- [ ] **Step 4: Present live verification & ask user confirmation before triggering the 25-worker full backfill run**
  Verify CI green, report repository URL and dataset slug, and trigger the initial 25-worker backfill workflow (confirming with user or triggering cleanly per their instructions).
