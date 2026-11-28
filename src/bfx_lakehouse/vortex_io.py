"""Compact Vortex writer, reader/verifier, and UTC year partitioner."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import vortex as vx


def write_vortex_compact(table: pa.Table, path: Path) -> Path:
    """Atomically write an Arrow Table in compact Vortex format and verify readability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vortex-", dir=path.parent) as temp:
        tmp_path = Path(temp) / path.name
        vx.io.VortexWriteOptions.compact().write(table, str(tmp_path))
        verify_vortex_file(tmp_path, expected_rows=table.num_rows, expected_schema=table.schema)
        tmp_path.replace(path)
    return path


def read_vortex_table(path: Path, columns: list[str] | None = None) -> pa.Table:
    """Read a Vortex file back into an Arrow Table."""
    vf = vx.open(str(path))
    reader = vf.to_arrow(projection=columns) if columns is not None else vf.to_arrow()
    return reader.read_all()


def _normalize_arrow_type(dtype: pa.DataType) -> pa.DataType:
    # Vortex deserializes Arrow UTF-8 string columns as string_view.
    if pa.types.is_string_view(dtype):
        return pa.string()
    return dtype


def align_partition_schema(table: pa.Table, target: pa.Schema) -> pa.Table:
    """Match a newer partition schema, allowing added nullable fields and UTF-8 aliases."""
    removed = set(table.column_names) - set(target.names)
    if removed:
        raise ValueError(f"Partition schema removed fields: {sorted(removed)}")
    columns = []
    for field in target:
        if field.name not in table.column_names:
            if not field.nullable:
                raise ValueError(f"New partition field must be nullable: {field.name}")
            columns.append(pa.nulls(table.num_rows, type=field.type))
            continue
        column = table[field.name]
        if _normalize_arrow_type(column.type) != _normalize_arrow_type(field.type):
            raise ValueError(
                f"Incompatible partition field {field.name}: {column.type} -> {field.type}"
            )
        if not field.nullable and column.null_count:
            raise ValueError(f"Existing partition field contains nulls: {field.name}")
        columns.append(column if column.type == field.type else column.cast(field.type))
    return pa.Table.from_arrays(columns, schema=target)


def verify_vortex_file(
    path: Path,
    expected_columns: list[str] | None = None,
    expected_rows: int | None = None,
    expected_schema: pa.Schema | None = None,
) -> int:
    """Verify a Vortex file scans cleanly to Arrow with expected shape and return row count."""
    table = read_vortex_table(path)
    if expected_columns is not None and list(table.column_names) != expected_columns:
        raise ValueError(
            f"Column mismatch in {path}: expected {expected_columns}, got {table.column_names}"
        )
    if expected_rows is not None and int(table.num_rows) != expected_rows:
        raise ValueError(
            f"Row count mismatch in {path}: expected {expected_rows}, got {table.num_rows}"
        )
    if expected_schema is not None:
        actual_fields = [
            (f.name, _normalize_arrow_type(f.type), f.nullable) for f in table.schema
        ]
        exp_fields = [
            (f.name, _normalize_arrow_type(f.type), f.nullable) for f in expected_schema
        ]
        if actual_fields != exp_fields:
            raise ValueError(
                f"Schema mismatch in {path}: expected {exp_fields}, got {actual_fields}"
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
