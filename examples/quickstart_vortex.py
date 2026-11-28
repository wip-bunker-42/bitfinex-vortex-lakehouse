"""Example: read Bitfinex Vortex partitions with vortex-data, PyArrow, Polars, or DuckDB."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import pyarrow as pa
import vortex as vx


def load_ohlcv_arrow(vortex_path: Path) -> pa.Table:
    """Load a `.vortex` partition directly into an Apache Arrow Table."""
    return vx.open(str(vortex_path)).to_arrow().read_all()


def load_ohlcv_clean(vortex_path: Path, include_outages: bool = False) -> pl.DataFrame:
    """Load a 1m OHLCV Vortex partition into a Polars DataFrame."""
    df = pl.from_arrow(load_ohlcv_arrow(vortex_path))
    if not include_outages:
        df = df.filter(pl.col("bar_status") != 2)
    return df


def query_ohlcv_duckdb(vortex_path: Path, limit: int = 10) -> pa.Table:
    """Query a `.vortex` partition in DuckDB via zero-copy PyArrow bridge (`pip install duckdb`)."""
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "DuckDB example requires optional dependency: pip install duckdb"
        ) from exc

    with duckdb.connect() as connection:
        connection.register("ohlcv", load_ohlcv_arrow(vortex_path))
        return connection.sql(
            "SELECT * FROM ohlcv WHERE bar_status != 2 ORDER BY ts_utc LIMIT ?",
            params=[int(limit)],
        ).to_arrow_table()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python examples/quickstart_vortex.py <path/to/2021.vortex>")
        sys.exit(1)
    vpath = Path(sys.argv[1])
    print(load_ohlcv_clean(vpath).head(10))
