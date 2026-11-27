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

Every `1m` / `1h` grid enforces Bitfinex exchange-liveness verification (`exchange_heartbeat_1m`):
- `0` (`observed`): Direct print returned by Bitfinex.
- `1` (`no_trade_ffill`, candle tables only): Exchange was live and fetch chunk verified complete, zero trades matched in that minute (`volume=0.0`, `close` carried forward, `is_filled=True`).
- `2` (`missing_source`): Exchange downtime, incomplete chunk coverage, or skipped `stats1`/`funding_stats` tick -> **value columns remain `NULL`** (never faked as zero-trade minutes).

## Quickstart

See [examples/quickstart_vortex.py](examples/quickstart_vortex.py) for loading `.vortex` partitions into PyArrow, Polars, or DuckDB.

## Automation Architecture

- **25-Worker Initial Backfill (`backfill-orchestrator.yml`):** Coordinates 20 GitHub Actions runners + 5 Kaggle CPU notebooks dynamically with sharded `checkpoints-v1` release persistence and IP-rotation on persistent `429` limits.
- **10-Day Incremental Sync (`incremental-sync.yml`):** Preserves immutable historical year partitions, verifies monotonic observed row counts via a zero-loss pre-publish gate, updates Kaggle without deleting prior versions, and commits `state/` to keep scheduled automation active inside GitHub's 60-day rule.
