"""Example: read Bitfinex Vortex partitions with vortex-data, PyArrow, and Polars."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import vortex as vx


def load_ohlcv_clean(vortex_path: Path, include_outages: bool = False) -> pl.DataFrame:
    """Load a 1m OHLCV Vortex partition into a Polars DataFrame."""
    tbl = vx.open(str(vortex_path)).to_arrow().read_all()
    df = pl.from_arrow(tbl)
    if not include_outages:
        df = df.filter(pl.col("bar_status") != 2)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python examples/quickstart_vortex.py <path/to/2021.vortex>")
        sys.exit(1)
    frame = load_ohlcv_clean(Path(sys.argv[1]))
    print(frame.head(10))
