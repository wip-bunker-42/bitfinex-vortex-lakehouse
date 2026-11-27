from pathlib import Path

import pyarrow as pa

from bfx_lakehouse.manifest import build_dataset_manifest, validate_zero_loss_upgrade
from bfx_lakehouse.vortex_io import write_vortex_compact


def test_gate_blocks_missing_or_shrunk_historical_partitions(tmp_path: Path) -> None:
    old_root = tmp_path / "old"
    t21 = pa.table(
        {
            "ts_utc": pa.array([1609459200000], type=pa.timestamp("ms", tz="UTC")),
            "bar_status": pa.array([0], type=pa.int8()),
        }
    )
    t26 = pa.table(
        {
            "ts_utc": pa.array(
                [1767225600000, 1767225660000], type=pa.timestamp("ms", tz="UTC")
            ),
            "bar_status": pa.array([0, 0], type=pa.int8()),
        }
    )
    write_vortex_compact(t21, old_root / "data/ohlcv_1m/tBTCUSD/2021.vortex")
    write_vortex_compact(t26, old_root / "data/ohlcv_1m/tBTCUSD/2026.vortex")
    prev = build_dataset_manifest(old_root, target_end_ms=1767225660000, version_label="v1")

    # 1. Missing 2021.vortex -> gate MUST fail!
    missing_root = tmp_path / "missing"
    write_vortex_compact(t26, missing_root / "data/ohlcv_1m/tBTCUSD/2026.vortex")
    m_missing = build_dataset_manifest(
        missing_root, target_end_ms=1767312000000, version_label="v2"
    )
    errs = validate_zero_loss_upgrade(prev, m_missing, missing_root, active_year=2026)
    assert any("2021.vortex" in e for e in errs)

    # 2. Shrunk observed count in active year 2026 -> gate MUST fail!
    shrunk_root = tmp_path / "shrunk"
    write_vortex_compact(t21, shrunk_root / "data/ohlcv_1m/tBTCUSD/2021.vortex")
    t26_shrunk = pa.table(
        {
            "ts_utc": pa.array([1767225600000], type=pa.timestamp("ms", tz="UTC")),
            "bar_status": pa.array([0], type=pa.int8()),
        }
    )
    write_vortex_compact(t26_shrunk, shrunk_root / "data/ohlcv_1m/tBTCUSD/2026.vortex")
    m_shrunk = build_dataset_manifest(shrunk_root, target_end_ms=1767312000000, version_label="v2")
    errs_shrunk = validate_zero_loss_upgrade(prev, m_shrunk, shrunk_root, active_year=2026)
    assert any("shrunk" in e.lower() or "2026.vortex" in e for e in errs_shrunk)

    # 3. Valid append in active year 2026 while 2021 stays byte-identical -> gate passes!
    good_root = tmp_path / "good"
    write_vortex_compact(t21, good_root / "data/ohlcv_1m/tBTCUSD/2021.vortex")
    t26_ext = pa.table(
        {
            "ts_utc": pa.array(
                [1767225600000, 1767225660000, 1767225720000],
                type=pa.timestamp("ms", tz="UTC"),
            ),
            "bar_status": pa.array([0, 0, 0], type=pa.int8()),
        }
    )
    write_vortex_compact(t26_ext, good_root / "data/ohlcv_1m/tBTCUSD/2026.vortex")
    m_good = build_dataset_manifest(good_root, target_end_ms=1767225720000, version_label="v2")
    assert validate_zero_loss_upgrade(prev, m_good, good_root, active_year=2026) == []
