# Bitfinex Vortex Lakehouse — System & Dataset Design

**Date:** 2026-11-27
**GitHub Organization:** `wip-bunker-42` (public repository, e.g., `wip-bunker-42/bitfinex-vortex-lakehouse`)
**Kaggle Owner & License:** `aqwefijkl` — Public Dataset, `CC-BY-NC-ND-4.0`
**Format:** Apache Arrow -> Vortex (`.vortex` via `vortex-data` using `VortexWriteOptions.compact()`)
**Coverage Window:** `2021-01-01T00:00:00Z` through live UTC (or asset/series launch date if later)

---

## 1. Intent & Goals

Build a clean, reproducible, research-grade public financial dataset on Kaggle from Bitfinex v2 public REST endpoints for quantitative strategy backtesting, microstructure research, and ML model training.

### Non-Goals & Anti-Goals
- **No futures/derivatives (`F0`):** Exclude all perpetual/derivatives pairs from liquidations and market tables.
- **No silent fake data:** Never fill exchange outages, API failures, or incomplete pagination windows as if they were zero-volume trading minutes.
- **No data loss across updates:** Never upload a 10-day incremental slice that overwrites or drops historical `2021..current` partitions on Kaggle.
- **No idle worker waste:** Do not park workers in static long sleeps on 429 penalties or leave fast workers idle while bottlenecks (`liquidations`, `stats1`) run.
- **No secret leakage:** `KAGGLE_API_TOKEN` lives exclusively in GitHub Actions Repository Secrets; Kaggle worker notebooks never receive GitHub write tokens.

---

## 2. Verified Data Scope & Source Mapping

All Bitfinex v2 identifiers and start boundaries were verified directly against `api-pub.bitfinex.com/v2`:

### 2.1 Trading Pairs (12 Pairs)

| User Pair | Bitfinex Symbol | Margin Eligible | Verified Candle Start (>= 2021-01-01) | Collected Datasets |
|---|---|---|---|---|
| `BTCUSD` | `tBTCUSD` | Yes | `2021-01-01 00:00 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `BTCUST` | `tBTCUST` | Yes | `2021-01-01 00:00 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `ETHUSD` | `tETHUSD` | Yes | `2021-01-01 00:00 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `SOLUST` | `tSOLUST` | Yes | `2021-02-25 11:10 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `XRPUSD` | `tXRPUSD` | Yes | `2021-01-01 00:00 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `XAUT:UST` | `tXAUT:UST` | Yes | `2021-01-01 00:06 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `ETHUST` | `tETHUST` | Yes | `2021-01-01 00:00 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `USTUSD` | `tUSTUSD` | Yes | `2021-01-01 00:00 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `ETH/BTC` | `tETHBTC` | Yes | `2021-01-01 00:01 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `XMR/USDT` | `tXMRUST` | Yes | `2021-01-01 00:02 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |
| `UDC/USDT:` | `tUDCUST` | **No (Spot-only)** | `2021-01-01 01:31 UTC` | 1m OHLCV only (`pos.size` & `credits.size.sym` not listed on Bitfinex) |
| `SOLBTC` | `tSOLBTC` | Yes | `2021-10-04 11:50 UTC` | 1m OHLCV, 1m `pos.size` (`long`/`short`) |

*Note:* Margin-eligible pairs have `pos.size` effective starts discovered dynamically (`sort=1&start=2021-01-01` -> earliest observed row), which may start later than spot candles (e.g., `tSOLBTC` margin stats start Oct 2021; `tXMRUST` `credits.size.sym` starts `2022-09-02`).

### 2.2 Funding Currencies (8 Currencies)

Currencies: `fUSD`, `fUST`, `fBTC`, `fETH`, `fSOL`, `fXRP`, `fXAUT`, `fXMR`.

1. **1m Funding Interest Rate Candles** (`/v2/candles/{key}/hist`, `limit=10000`):
   - `a30_p2_p30`: `trade:1m:{fc}:a30:p2:p30` (2–30d funding periods; starts `2021-01-01`, except `fSOL` at `2021-05-31 12:50 UTC`).
   - `a120_p2_p120`: `trade:1m:{fc}:a120:p2:p120` (2–120d funding periods; starts `2023-04-24`/`2023-04-25` when Bitfinex added 120d funding).
2. **Hourly Funding Stats & FRR** (`/v2/funding/stats/{fc}/hist`, `limit=250`, no `sort`, reverse via `end`, timestamps at `:05:00 UTC`):
   - Captures all non-placeholder fields returned in the same payload: `mts`, `frr` (`1/365` daily unit), `avg_period`, `funding_amount`, `funding_amount_used`, `funding_below_threshold`.
   - `fSOL` starts after Jan 2021 (discovered dynamically via binary/coarse reverse probe or `end` scan until `[]`).
3. **1m Total Funding & Used Funding** (`/v2/stats1/{key}/hist`, `limit=10000`):
   - Total active funding: `funding.size:1m:{fc}`
   - Total used funding: `credits.size:1m:{fc}`
4. **1m Funding Used per Trading Pair** (`/v2/stats1/credits.size.sym:1m:{fc}:{sym}/hist`, `limit=10000`):
   - Collected for all **22 active `(funding_currency, margin_pair)` combinations** covering both sides of every margin pair (quote currency borrowed on longs + base currency borrowed on shorts):
     - `(fUSD, tBTCUSD)`, `(fBTC, tBTCUSD)`
     - `(fUST, tBTCUST)`, `(fBTC, tBTCUST)`
     - `(fUSD, tETHUSD)`, `(fETH, tETHUSD)`
     - `(fUST, tSOLUST)`, `(fSOL, tSOLUST)`
     - `(fUSD, tXRPUSD)`, `(fXRP, tXRPUSD)`
     - `(fUST, tXAUT:UST)`, `(fXAUT, tXAUT:UST)`
     - `(fUST, tETHUST)`, `(fETH, tETHUST)`
     - `(fUSD, tUSTUSD)`, `(fUST, tUSTUSD)`
     - `(fBTC, tETHBTC)`, `(fETH, tETHBTC)`
     - `(fUST, tXMRUST)`, `(fXMR, tXMRUST)`
     - `(fBTC, tSOLBTC)`, `(fSOL, tSOLBTC)`

### 2.3 Liquidations (`/v2/liquidations/hist`, `limit=500`)
- Bitfinex provides one global feed across all pairs with no server-side symbol filter.
- Filter out all derivatives/futures pairs (`symbol` in `conf/pub:list:pair:futures` OR containing `F0` / `F0:` suffix) to retain **spot/margin liquidations only**.
- Retain all spot/margin symbols (including market-wide non-target spot/margin symbols) and attach an explicit `is_target_pair: bool` flag for instant filtering to the 12 core pairs.

---

## 3. Architecture & Chosen Approach (Approach 1 + IP Rotation)

We adopt **Approach 1: GitHub Actions Coordinator + Rolling Checkpoint Releases + Short-Batch Re-queued Workers (20 GH Runners + 5 Kaggle CPU Notebooks)** enhanced with **early IP-rotation exit on persistent 429 bans**:

```text
                       +--------------------------------------+
                       |   GitHub Actions Orchestrator        |
                       |   - Holds KAGGLE_API_TOKEN secret    |
                       |   - Builds / updates task queue      |
                       |   - Polls Kaggle & GH worker runs    |
                       +------------------+-------------------+
                                          |
                 +------------------------+------------------------+
                 |                                                 |
                 v                                                 v
  +------------------------------+                 +-------------------------------+
  |  20 GitHub Actions Workers   |                 |   5 Kaggle CPU Notebooks      |
  |  (ubuntu-latest, 20 IPs)     |                 |   (worker-1..5, 5 IPs)        |
  |  - Claim chunks dynamically  |                 |   - Run ~15-20m batches       |
  |  - Multi-bucket pacing       |                 |   - Write chunks to /working  |
  |  - Upload each chunk as soon |                 |   - Exit cleanly on done or   |
  |    as done to checkpoints-v1 |                 |     persistent 429 (new IP)   |
  +--------------+---------------+                 +---------------+---------------+
                 |                                                 |
                 |        kaggle kernels output -> upload          |
                 +------------------------+------------------------+
                                          |
                                          v
                       +--------------------------------------+
                       |  GitHub Release `checkpoints-v1`     |
                       |  + Immutable Task Completion Ledger  |
                       +------------------+-------------------+
                                          |
                                          v
                       +--------------------------------------+
                       |  Cleaner, Validator & Vortex Builder |
                       |  - Exchange heartbeat outage detect  |
                       |  - Yearly .vortex compact partitions |
                       |  - Pre-publish zero-loss checks      |
                       +------------------+-------------------+
                                          |
                                          v
                       +--------------------------------------+
                       |  Public Kaggle Dataset (CC-BY-NC-ND) |
                       +--------------------------------------+
```

### 3.1 Pagination Invariants & Edge Cases
1. **Cursor Safety (`HTTP 500` prevention):** Always verify `start < end` before any HTTP call; never issue a request when `start >= end`.
   - For `candles` & `stats1` (`sort=1`): advance forward cursor strictly by `max_observed_ts + 1` ms (1m resolution means timestamps are spaced by >= 60,000 ms).
   - For `liquidations` (`sort=1`, millisecond resolution): when `len(rows) < limit` (`< 500`), advance by `max_observed_ts + 1` ms; when `len(rows) == 500` and `max_observed_ts > min_observed_ts`, advance to `max_observed_ts` (re-querying only the boundary millisecond so same-millisecond partial fills are never split/lost across pages, then deduplicating on the full event key); if `len(rows) == 500` and `max_observed_ts == min_observed_ts`, advance `max_observed_ts + 1` and record an `ms_overflow` warning flag.
   - For `funding/stats` (no `sort`, reverse via `end`): advance reverse cursor strictly by `min_observed_ts - 1` ms (`end`).
2. **Exhaustive Paging:** Never terminate pagination when `0 < len(rows) < limit` (Bitfinex returns partial pages due to server-side filtering or sparse activity). Stop **only** when `rows == []` OR the next cursor crosses the slice boundary (`next_start >= slice_end` or `next_end <= slice_start`).
3. **Null-Safe Keys:** Liquidations `price_acquired` (index `[11]`) and reserved fields can be `None`; sorting, deduplication, and Arrow schema conversion explicitly accept nullable `float64`.
4. **Reverse Pagination for `/v2/funding/stats`:** This endpoint ignores `sort` and pages backwards from `end` (`limit=250`, `:05:00 UTC`). Chunks slice `[slice_start, slice_end]` by walking `end` backwards until `rows == []` or `min_ts <= slice_start`.

### 3.2 Rate-Limit Control & IP-Rotation Strategy (25 Independent IPs)
Bitfinex endpoints enforce distinct per-IP sliding limits (and prolonged multi-minute penalties if repeatedly tripped):
- `candles`: `30 req/min` -> worker token bucket paced at **`26 req/min`** (`~2.3s` spacing with tiny jitter)
- `stats1`: `15 req/min` -> worker token bucket paced at **`12 req/min`** (`~5.0s` spacing)
- `funding/stats`: conservative **`12 req/min`** (same bucket budget protection as `stats1` to avoid cross-tripping `11010`)
- `liquidations`: `3 req/min` -> worker token bucket paced at **`2.6 req/min`** (`~23.1s` spacing)

**Handling 429 & Long Sessions ("No Idle Waiting + Fresh Replacement Worker"):**
- **Smart Bucket Switch Once, Never Sleep 5 Minutes:**
  1. On first `HTTP 429` (`ERR_RATE_LIMIT` / `11010`) in bucket `B`, pause requests to `B` on that worker and immediately flush/persist all completed chunks so far.
  2. If the worker still has pending chunks in a *different, unblocked* endpoint bucket `B2` (e.g., `stats1` hit 429 while `candles` or `liquidations` is clean), immediately switch to `B2`.
  3. If `B2` ALSO returns `429` (indicating an IP-wide / Cloudflare cooldown) OR no other healthy bucket remains: **exit the worker immediately** with status `"rotate_ip"` rather than sleeping 5 minutes on a blocked IP!
- **Fresh Worker Replacement ("الي يخلص نشغله تاني — ونقوم واحد غيره"):**
  - Whenever a GitHub worker completes its ~20–25 min batch (or exits early for IP rotation), the orchestrator immediately launches a **brand-new workflow run / job** (getting a fresh ephemeral Azure VM & fresh IP in ~45s).
  - Whenever any of the 5 Kaggle CPU notebooks (`worker-1`..`worker-5`) finishes its ~15–20 min batch (or exits early on 429), the orchestrator pulls `/kaggle/working/` outputs via `kaggle kernels output`, validates & saves them to `checkpoints-v1`, and immediately invokes `kaggle kernels push` for a **new run** (spinning up a fresh container/IP).
- **Pre-Listing Discovery Pass:** Before queuing heavy chunks, a tiny discovery step probes `sort=1&start=2021-01-01&limit=1` (and reverse boundary for `funding/stats`) for every series so chunks start at each series' true launch date rather than wasting API calls on empty pre-listing years.

### 3.3 Chunk-by-Chunk Durability
- Work is split into bounded, deterministic chunks (`chunk_id`, `endpoint_family`, `symbol`, `start_ms`, `end_ms`), serialized into `tasks_manifest.json`.
- A chunk is marked `COMPLETE` in `checkpoints-v1` **only** after full pagination passes without unrecovered errors and writes a verified `.parquet` / `.vortex` shard + SHA256 + coverage metadata `(chunk_start_ms, chunk_end_ms, row_count, min_ts, max_ts)`.
- GitHub runners upload each chunk asset to `checkpoints-v1` **immediately as each chunk completes** (so an unexpected crash loses at most the 1 in-flight chunk).
- Kaggle workers keep batches short (~15–20 min) so completed chunks land in `checkpoints-v1` frequently.

---

## 4. Data Cleaning & Vortex Lakehouse Schema

### 4.1 Exchange Heartbeat & Outage vs Zero-Trade Distinction
To strictly prevent treating exchange outages or fetch glitches as empty trading minutes:

1. **Verified Coverage Gate:** A minute `t` in any series can only be considered `no_trade_ffill` if `t` falls inside a chunk with `status == COMPLETE` covering `[chunk_start_ms, chunk_end_ms]`.
2. **Multi-Signal `exchange_heartbeat_1m`:**
   For every UTC minute `t` from `2021-01-01T00:00:00Z` to `target_end_utc`, `exchange_alive(t)` is `True` iff at least one of the following observed prints exists at `t`:
   - Any 1m trade candle in `{tBTCUSD, tETHUSD, tBTCUST, tETHUST, tXRPUSD}`
   - `tBTCUSD` `pos.size` (`long` or `short`)
   - `fUSD` `funding.size` or `credits.size`
   *(Because `stats1` emits every 60s even when values are constant, absence of ALL 7 liquid candle + `stats1` signals guarantees Bitfinex was unreachable/halted at minute `t`.)*
3. **Bar / Row Status Encoding (`0`, `1`, `2`):**
   - `0 = observed`: Directly returned by Bitfinex API.
   - `1 = no_trade_ffill` *(candle tables only: `ohlcv_1m`, `funding_rates_1m`)*: Omitted by Bitfinex, **and** `exchange_alive(t) == True`, **and** chunk is verified `COMPLETE` -> `open = high = low = close = prev_close`, `volume = 0.0`, `is_filled = True`. *(If no prior `prev_close` exists yet, wait until first observed print; never extrapolate backwards.)*
   - `2 = missing_source`: Either `exchange_alive(t) == False` (exchange outage/maintenance), **or** `stats1` / `funding/stats` skipped an expected tick (since they emit every period even when unchanged, missing rows are genuine source gaps!), **or** chunk coverage is incomplete -> affected stream value columns are `NULL` (`is_filled = False` on candle tables).

### 4.2 Normalization, Deduplication & Table Schemas
- **Timestamps:** All tables use `ts_utc: timestamp[ms, tz=UTC]` aligned to exact minute boundaries (`:00.000`) for `1m` tables and exact `:05:00.000 UTC` boundaries for `funding_stats_1h`.
- **Single-Stream `1m` Tables (`ohlcv_1m`, `funding_rates_1m`, `funding_pair_credits_1m`):**
  - Deduplicated on `ts_utc`.
  - `ohlcv_1m` and `funding_rates_1m` reorder Bitfinex `[MTS, OPEN, CLOSE, HIGH, LOW, VOLUME]` to `ts_utc, open, high, low, close, volume, bar_status (int8), is_filled (bool)`. Validate `volume >= 0` and OHLC bounds (`high = max(high, open, close)`, `low = min(low, open, close)` only on finite observed prints; log any upstream OHLC adjustment count in `manifest.json`).
  - `funding_pair_credits_1m` (`credits.size.sym`): `ts_utc, credits_size (float64), bar_status (int8: 0=observed, 2=missing_source)`.
- **Joined Dual-Stream `1m` Tables (`positions_1m`, `funding_metrics_1m`) — Independent Per-Column Status:**
  - Rather than letting one missing sibling tick discard valid observations from the other endpoint, joined wide tables carry **per-series status columns** (`0 = observed`, `2 = missing_source`, with `NULL` ONLY on the missing stream's value column):
    - `positions_1m`: `ts_utc, pos_long (float64), pos_short (float64), long_short_ratio (float64, null if either missing or pos_short==0), long_status (int8), short_status (int8)` — grid starts at `min(first_long_ts, first_short_ts)`, and before the later-starting side exists its status is `2` (`missing_source`) / `NULL` while preserving the active side.
    - `funding_metrics_1m`: `ts_utc, funding_size (float64), credits_size (float64), utilization_ratio (float64, null if either missing or funding_size==0), funding_status (int8), credits_status (int8)` — same independent status preservation.
- **Hourly Table (`funding_stats_1h`):**
  - Normalized onto a dense hourly `:05:00.000 UTC` grid (`ts_utc`) from each currency's first observed `:05:00` print to the latest completed `:05:00 UTC` hour.
  - Observed snapshots falling within `±60s` of a `:05:00` slot snap `ts_utc` to that exact slot while preserving `source_ts_utc (timestamp[ms, tz=UTC])`; missing hours (including during Bitfinex downtime) emit `row_status = 2` (`missing_source`) with `NULL` metric columns — never forward-filled.
  - Columns: `ts_utc, source_ts_utc, frr_raw (float64, 1/365 daily unit), frr_daily (float64, frr_raw * 365.0), frr_apr (float64, frr_raw * 365.0 * 365.0), avg_period (float64), funding_amount (float64), funding_amount_used (float64), funding_below_threshold (float64), row_status (int8: 0=observed, 2=missing_source)`.
- **Event Table (`liquidations`) — Full Event-Lifecycle Retention:**
  - Retains every liquidation lifecycle event (`is_match=0` trigger, `is_match=1` execution, and all partial-liquidation tranches) rather than collapsing by `pos_id` (users can `GROUP BY pos_id` downstream without losing fill trajectories).
  - Deduplicated on the full null-safe event identity `(pos_id, ts_utc, symbol, is_match, is_market_sold, amount_signed, base_price, price_acquired)` and sorted deterministically by `(ts_utc, pos_id, symbol, is_match, is_market_sold, amount_signed, price_acquired_nullable)`.
  - Columns: `pos_id (int64), ts_utc (timestamp[ms, tz=UTC]), symbol (string), is_target_pair (bool), side (string: "long"|"short"), amount_signed (float64), abs_amount (float64), base_price (float64), price_acquired (float64, nullable), is_match (int8), is_market_sold (int8)`.

### 4.3 Partition Layout (`.vortex` via `VortexWriteOptions.compact()`)

```text
dataset_root/
  README.md                          # Schema, unit docs, heartbeat rules, Polars/DuckDB/PyArrow examples
  dataset-metadata.json              # aqwefijkl/<slug>, license CC-BY-NC-ND-4.0
  manifest.json                      # Version, UTC watermark, per-file SHA256, row & status counts
  data/
    exchange_heartbeat_1m/{year}.vortex
    ohlcv_1m/{pair_slug}/{year}.vortex
    positions_1m/{pair_slug}/{year}.vortex
    funding_rates_1m/{fcur}/{agg}/{year}.vortex        # agg in {a30_p2_p30, a120_p2_p120}
    funding_metrics_1m/{fcur}/{year}.vortex            # funding_size + credits_size joined on ts_utc
    funding_pair_credits_1m/{fcur}/{pair_slug}/{year}.vortex
    funding_stats_1h/{fcur}/{year}.vortex
    liquidations/{year}.vortex
```

*(Note: `pair_slug` replaces `:` with `_` in filenames, e.g., `tXAUT_UST`, while preserving the exact canonical Bitfinex symbol `tXAUT:UST` in metadata/columns.)*

---

## 5. Automated 10-Day Incremental Sync, Zero-Loss & 60-Day Keepalive

1. **Schedule:** Workflow `incremental-sync.yml` runs on a lightweight 2-day cron gate (`0 2 */2 * *`) + `workflow_dispatch`, checking `state/sync_state.json`: if `now_utc - last_successful_sync_utc < 10 days`, exits immediately in seconds; once `>= 10 days`, runs full incremental sync. *(Using a 10-day elapsed check avoids cron calendar drift between 28/30/31-day months.)*
2. **Incremental Fetch:**
   - Reads `state/manifest.json` from `main`.
   - Fetches from `max(2021_start, last_ts - 60 minutes)` to `now_utc` (capped to last completed UTC minute `floor(now, 1m) - 60s` so open in-progress candles are never frozen!) across parallel GitHub runners (and Kaggle if delta is large).
3. **Zero-Data-Loss Staging & Pre-Publish Gate:**
   - Downloads existing Kaggle dataset files into staging (verifying every immutable historical year `2021..prev_year` matches `state/manifest.json` SHA256!).
   - Updates **only** the affected partition year(s) (re-evaluating `exchange_heartbeat_1m` for the new window + merging with a 60-minute overlap).
   - **Hard Safety Assertions before `kaggle datasets version`:**
     - Total file set is a superset of prior `manifest.json` files (zero missing historical partitions).
     - Untouched historical partitions have identical SHA256.
     - Updated year partitions have `min_ts == previous_min_ts`, `max_ts >= previous_max_ts`, and `observed_counts >= previous_observed_counts` tracked per series/sub-column (`observed_rows` for single-stream tables; `long_observed_rows` & `short_observed_rows` / `funding_observed_rows` & `credits_observed_rows` for joined wide tables).
     - Every `.vortex` file opens and scans cleanly via `vortex.open(...).to_arrow()`.
   - Uploads new version via `kaggle datasets version -p staging -m "..." -t -r skip` (never passing `-d`, preserving prior Kaggle versions too).
4. **60-Day Keepalive Guarantee:**
   - Every successful 10-day sync commits updated `state/sync_state.json` & `state/manifest.json` to `main`, naturally keeping repository commit activity every 10 days (well inside GitHub's 60-day limit).
   - A backup `keepalive.yml` runs monthly (`0 0 1 * *`) and creates a minimal state/keepalive commit if `>= 45 days` have passed since the last commit on `main`.

---

## 6. Decisions Made & Open Implementation Details

### Decisions Established
- **Org & Repo:** Public repo under `wip-bunker-42`; dataset public on Kaggle under `aqwefijkl` with `CC-BY-NC-ND-4.0`.
- **Schema & Cleaning:** Separate domain tables in yearly `.vortex` (`compact`) partitions, normalized `1m` UTC grid with `exchange_heartbeat_1m` separating `observed` (`0`), `no_trade_ffill` (`1`), and `missing_source` (`2`, `NULL`).
- **Liquidations:** All non-`F0` spot/margin liquidations retained with `is_target_pair` boolean.
- **Worker Strategy:** 20 GitHub runners + 5 Kaggle CPU notebooks sharing dynamic task queue + `checkpoints-v1` GitHub Release + early worker rotation on persistent 429s.

### Engineering Calls Made (Resolved from Builder Check — For Your Verification)
- **Liquidations Granularity (Our Call):** Retain **full event-lifecycle rows** (every trigger `is_match=0`, execution `is_match=1`, and partial fill tranche, deduplicated on full event tuple with boundary-millisecond overlap safety) rather than collapsing to one row per `pos_id`, preserving 100% of raw fill/trigger data for microstructure & ML while allowing `GROUP BY pos_id` anytime.
- **Joined `stats1` Tables (`positions_1m` & `funding_metrics_1m`, Our Call):** Store in **wide schema** with **independent per-series status flags** (`long_status`/`short_status`, `funding_status`/`credits_status`) so a missing tick or later launch on one side never discards valid observed prints on the sibling side.
- **`funding_stats_1h` Grid (Our Call):** Materialize on a **dense hourly `:05:00.000 UTC` grid** with `row_status` (`0=observed`, `2=missing_source` + `NULL` values on skipped/outage hours — never forward-filled).

### Left to the Implementation Plan / Builder
- Exact repository slug under `wip-bunker-42` and Kaggle dataset slug under `aqwefijkl`.
- Exact Python library stack (`httpx` / `urllib3`, `polars` / `pyarrow`, `vortex-data`, `pytest`, `ruff`).
- Exact chunk duration sizing per endpoint family (`candles`, `stats1`, `funding_stats`, `liquidations`) tuned to keep Kaggle runs ~15–20 min and GitHub runner batches ~20–25 min.
- Exact orchestration mechanism between the GitHub orchestrator job and worker matrix (`workflow_dispatch` re-triggering vs coordinator loop).
