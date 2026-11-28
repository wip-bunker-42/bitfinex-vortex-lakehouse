from pathlib import Path

import pyarrow as pa

from bfx_lakehouse.vortex_io import (
    partition_table_by_year,
    read_vortex_table,
    verify_vortex_file,
    write_vortex_compact,
)


def test_vortex_compact_roundtrip_with_utc_timestamp_and_nulls(tmp_path: Path) -> None:
    tbl = pa.table(
        {
            "ts_utc": pa.array([1609459200000, 1640995200000], type=pa.timestamp("ms", tz="UTC")),
            "val": pa.array([1.25, None], type=pa.float64()),
            "bar_status": pa.array([0, 2], type=pa.int8()),
        }
    )
    parts = partition_table_by_year(tbl)
    assert set(parts.keys()) == {2021, 2022}
    out = write_vortex_compact(parts[2021], tmp_path / "2021.vortex")
    assert verify_vortex_file(out, ["ts_utc", "val", "bar_status"]) == 1
    proj = read_vortex_table(out, columns=["ts_utc", "val"])
    assert proj.column_names == ["ts_utc", "val"]


def test_verify_vortex_file_checks_expected_rows_and_schema(tmp_path: Path) -> None:
    import pytest

    tbl = pa.table(
        {
            "ts_utc": pa.array([1609459200000, 1609459260000], type=pa.timestamp("ms", tz="UTC")),
            "sym": pa.array(["tBTCUSD", "tETHUSD"], type=pa.string()),
            "bar_status": pa.array([0, 0], type=pa.int8()),
        }
    )
    out = write_vortex_compact(tbl, tmp_path / "ok.vortex")
    assert verify_vortex_file(
        out,
        expected_columns=["ts_utc", "sym", "bar_status"],
        expected_rows=2,
        expected_schema=tbl.schema,
    ) == 2
    with pytest.raises(ValueError, match="Row count mismatch"):
        verify_vortex_file(out, expected_rows=3)
