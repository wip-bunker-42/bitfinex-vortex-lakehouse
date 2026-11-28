# Bitfinex Vortex Lakehouse

Public market, margin positioning, funding rate and utilization, and spot, margin, and futures liquidation data from Bitfinex since 2021-01-01. The data is published on Kaggle in compact **Vortex** (`.vortex`) format under **`CC-BY-NC-ND-4.0`**.

- **Kaggle Dataset:** `https://www.kaggle.com/datasets/aqwefijkl/bitfinex-spot-margin-funding-vortex`
- **License:** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC-BY-NC-ND-4.0`)

## Covered Assets & Frequencies

- **Trading Pairs (12):** `tBTCUSD`, `tBTCUST`, `tETHUSD`, `tSOLUST` (from `2021-02-25`), `tXRPUSD`, `tXAUT:UST`, `tETHUST`, `tUSTUSD`, `tETHBTC`, `tXMRUST`, `tUDCUST` (**spot-only**, no margin stats), `tSOLBTC` (from `2021-10-04`).
- **Funding Currencies (8):** `fUSD`, `fUST`, `fBTC`, `fETH`, `fSOL` (from May 2021), `fXRP`, `fXAUT`, `fXMR`.
  - 1m funding interest rate candles: `a30:p2:p30` (<=30d) & `a120:p2:p120` (<=120d, from `2023-04-24`).
  - 1m `funding.size`, `credits.size`, and all 22 active margin-pair `credits.size.sym` streams.
  - Hourly `:05:00 UTC` `funding/stats` snapshots (`frr_raw` in 1/365 units, `frr_daily`, `frr_apr`, `avg_period`, `funding_amount`, `funding_amount_used`, `funding_below_threshold`).
- **Liquidations** include spot, margin, and futures lifecycle events. Use `is_futures` to select futures and `is_target_pair` to select the core spot pairs.

## Data Quality & Outage Distinction

The `exchange_heartbeat_1m` table records exchange liveness for the minute and hour grids.
- `0` (`observed`): Direct print returned by Bitfinex.
- `1` (`no_trade_ffill`, candle tables only): The exchange was live, the completed fetch chunk contains a valid observation for that feed, and the feed returned no trade for the minute. The bar carries the previous close with `volume=0.0` and `is_filled=True`.
- `2` (`missing_source`): Exchange downtime, incomplete chunk coverage, or skipped `stats1`/`funding_stats` tick -> **value columns remain `NULL`** (never faked as zero-trade minutes).

## Quickstart

See [examples/quickstart_vortex.py](examples/quickstart_vortex.py) for loading `.vortex` partitions into PyArrow, Polars, or DuckDB.

## Automation Architecture

Install the tested Kaggle CLI and SDK alongside the package for local orchestration with
`pip install -e ".[kaggle]"`.

- **Initial backfill** coordinates up to 20 GitHub Actions runners and five Kaggle CPU notebooks. Each GitHub worker slot writes batches to its own private Kaggle checkpoint dataset. The coordinator publishes completed notebook batches and worker assignments to private Kaggle datasets.
- **Daily Incremental Sync (`incremental-sync.yml`)** runs at 02:00 UTC. It skips a repeat run for the same UTC collection date unless forced. Successful runs preserve historical partitions and prior Kaggle versions, then commit the updated `state/`.
- The manifest records `collection_end_exclusive_ms` as the common collection boundary. `target_end_ms` remains the start of the last complete candle minute for existing consumers.
- The private Kaggle dataset configured by `BFX_CHECKPOINT_DATASET` freezes the backfill bounds before discovery. A resumed dispatch uses those bounds. The assembler restores the exact Kaggle versions named in the checkpoint indexes and verifies their hashes and row counts.
- Incremental sync saves page batches to Kaggle against the published baseline. It checks prior observations in the overlap by timestamp and stream, and checks liquidations by full event identity. Use `--allow-observation-corrections` for verified changes to existing grid values.
- Bootstrap creates the dataset once. Both publication workflows verify the exact Kaggle version, manifest, and partition hashes before advancing repository state. An ambiguous submission is reconciled from the existing journal before any replacement upload. The keepalive runs daily at 00:00 UTC and commits only after at least 45 days of inactivity.
