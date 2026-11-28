# Bitfinex Vortex Lakehouse

Clean, reproducible public market, margin positioning, funding rate/utilization, and spot/margin liquidation dataset from Bitfinex (`2021-01-01` -> present), published in compact **Vortex** (`.vortex`) format to Kaggle under **`CC-BY-NC-ND-4.0`**.

- **Kaggle Dataset:** `https://www.kaggle.com/datasets/aqwefijkl/bitfinex-spot-margin-funding-vortex`
- **License:** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC-BY-NC-ND-4.0`)

## Covered Assets & Frequencies

- **Trading Pairs (12):** `tBTCUSD`, `tBTCUST`, `tETHUSD`, `tSOLUST` (from `2021-02-25`), `tXRPUSD`, `tXAUT:UST`, `tETHUST`, `tUSTUSD`, `tETHBTC`, `tXMRUST`, `tUDCUST` (**spot-only**, no margin stats), `tSOLBTC` (from `2021-10-04`).
- **Funding Currencies (8):** `fUSD`, `fUST`, `fBTC`, `fETH`, `fSOL` (from May 2021), `fXRP`, `fXAUT`, `fXMR`.
  - 1m funding interest rate candles: `a30:p2:p30` (<=30d) & `a120:p2:p120` (<=120d, from `2023-04-24`).
  - 1m `funding.size`, `credits.size`, and all 22 active margin-pair `credits.size.sym` streams.
  - Hourly `:05:00 UTC` `funding/stats` snapshots (`frr_raw` in 1/365 units, `frr_daily`, `frr_apr`, `avg_period`, `funding_amount`, `funding_amount_used`, `funding_below_threshold`).
- **Liquidations:** All non-`F0` spot/margin liquidation lifecycle events (`is_match=0/1`, `price_acquired` nullable, `is_target_pair` flag).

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

- **25-Worker Initial Backfill (`backfill-orchestrator.yml`):** Coordinates 20 GitHub Actions runners + 5 Kaggle CPU notebooks dynamically with sharded `checkpoints-v1` release persistence and IP-rotation on persistent `429` limits.
- **Daily Incremental Sync (`incremental-sync.yml`)** runs at 02:00 UTC. It skips a repeat run for the same UTC collection date unless forced. Successful runs preserve historical partitions and prior Kaggle versions, then commit the updated `state/`.
- The manifest records `collection_end_exclusive_ms` as the common collection boundary. `target_end_ms` remains the start of the last complete candle minute for existing consumers.
- A backfill release freezes its start and end before discovery. A resumed dispatch must use the same bounds. Checkpoints use immutable, checksum-addressed payloads and a verified completion receipt. The assembler downloads only the manifest's files from the public release.
- Incremental sync checkpoints pages against the published baseline. It checks prior observations in the overlap by timestamp and stream, and checks liquidations by full event identity. Use `--allow-observation-corrections` for verified changes to existing grid values.
- Bootstrap creates the dataset once. Both publication workflows verify the exact Kaggle version, manifest, and partition hashes before advancing repository state. An ambiguous submission is reconciled from the existing journal before any replacement upload. The keepalive runs daily at 00:00 UTC and commits only after at least 45 days of inactivity.
