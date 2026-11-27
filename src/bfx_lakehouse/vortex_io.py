"""Compact Vortex writer, reader/verifier, and UTC year partitioner."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import vortex as vx


def write_vortex_compact(table: pa.Table, path: Path) -> Path:
    """Atomically write an Arrow Table in compact Vortex format and verify readability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    vx.io.VortexWriteOptions.compact().write(table, str(tmp_path))
    # Verify readability before replacing final target
    verify_vortex_file(tmp_path, expected_columns=list(table.column_names))
    tmp_path.replace(path)
    return path


def read_vortex_table(path: Path, columns: list[str] | None = None) -> pa.Table:
    """Read a Vortex file back into an Arrow Table."""
    vf = vx.open(str(path))
    reader = vf.to_arrow(projection=columns) if columns is not None else vf.to_arrow()
    return reader.read_all()


def verify_vortex_file(path: Path, expected_columns: list[str] | None = None) -> int:
    """Verify a Vortex file scans cleanly to Arrow and return its row count."""
    table = read_vortex_table(path)
    if expected_columns is not None and list(table.column_names) != expected_columns:
        raise ValueError(
            f"Column mismatch in {path}: expected {expected_columns}, got {table.column_names}"
        )
    return int(table.num_rows)


def partition_table_by_year(table: pa.Table, ts_col: str = "ts_utc") -> dict[int, pa.Table]:
    """Split an Arrow Table into sorted per-UTC-year subtables."""
    if table.num_rows == 0:
        return {}
    years = pc.year(table[ts_col]).to_pylist()
    unique_years = sorted({int(y) for y in years if y is not None})
    if len(unique_years) == 1:
        return {unique_years[0]: table}

    result: dict[int, pa.Table] = {}
    years_arr = pc.year(table[ts_col])
    for yr in unique_years:
        mask = pc.equal(years_arr, yr)
        result[yr] = table.filter(mask)
    return result
