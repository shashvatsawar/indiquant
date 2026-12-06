"""Unit tests for NSE trading calendar, immutable raw storage, DuckDB, and approval gates."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.ingestion.local_csv import LocalVendorAdapter
from indiquant.data.ingestion.nse_udiff import parse_nse_bhavcopy_df
from indiquant.data.storage import MarketDataStore


def test_nse_calendar_holidays_and_special_sessions() -> None:
    cal = NSETradingCalendar()
    # Republic Day 2024 is an NSE holiday (Friday)
    assert not cal.is_trading_day(date(2024, 1, 26))
    # Independence Day 2024 is an NSE holiday (Thursday)
    assert not cal.is_trading_day(date(2024, 8, 15))
    # Regular weekday
    assert cal.is_trading_day(date(2024, 8, 16))
    # Normal Saturday is closed
    assert not cal.is_trading_day(date(2024, 8, 17))
    # Special Union Budget Saturday 2025-02-01 is OPEN
    assert cal.is_trading_day(date(2025, 2, 1))

    expiries = cal.monthly_fno_expiry_days(date(2024, 1, 1), date(2024, 12, 31))
    assert len(expiries) == 12
    assert all(cal.is_trading_day(e) for e in expiries)


def test_immutable_raw_storage_and_approval_gate(tmp_path: Path) -> None:
    store = MarketDataStore(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        duckdb_path=tmp_path / "processed" / "test.duckdb",
    )
    sample = pd.DataFrame(
        {
            "date": [date(2024, 7, 1), date(2024, 7, 2)],
            "security_id": ["INE002A01018", "INE002A01018"],
            "symbol": ["RELIANCE", "RELIANCE"],
            "open": [3100.0, 3120.0],
            "high": [3130.0, 3150.0],
            "low": [3090.0, 3110.0],
            "close": [3120.0, 3140.0],
            "volume": [5_000_000.0, 4_800_000.0],
        }
    )

    raw_path = store.write_raw_snapshot(sample, provider="nse_udiff", partition_key="2024-07")
    assert store.verify_raw_integrity(raw_path)

    # Attempting to overwrite immutable raw partition raises FileExistsError
    with pytest.raises(FileExistsError):
        store.write_raw_snapshot(sample, provider="nse_udiff", partition_key="2024-07")

    # Processed dataset starts UNAPPROVED -> require_approved=True MUST raise PermissionError
    _, prov = store.write_processed_bars(
        sample,
        dataset_id="nse_test_ds",
        source_provider="nse_udiff",
        survivorship_bias_free=True,
        includes_delisted=True,
        validation_approved=False,
    )
    assert not prov.validation_approved
    with pytest.raises(PermissionError):
        store.read_processed_bars("nse_test_ds", require_approved=True)

    # Mark approved -> readable + queryable via DuckDB
    store.mark_dataset_validation("nse_test_ds", approved=True)
    loaded = store.read_processed_bars("nse_test_ds", require_approved=True)
    assert len(loaded) == 2

    duck_res = store.query_duckdb("SELECT COUNT(*) AS cnt FROM nse_test_ds")
    assert int(duck_res["cnt"].iloc[0]) == 2


def test_parse_nse_udiff_and_legacy_bhavcopy() -> None:
    udiff_raw = pd.DataFrame(
        {
            "TradDt": ["2024-07-08", "2024-07-08"],
            "TckrSymb": ["RELIANCE", "GOI_BOND"],
            "ISIN": ["INE002A01018", "IN0020200011"],
            "SctySrs": ["EQ", "GS"],
            "OpnPric": [3180.0, 100.0],
            "HghPric": [3210.0, 100.5],
            "LwPric": [3165.0, 99.8],
            "ClsPric": [3202.5, 100.2],
            "PrvsClsgPric": [3180.0, 100.0],
            "TtlTradgVol": [6_100_000, 1000],
            "TtlTrfVal": [19_500_000_000.0, 100_000.0],
            "TtlNbOfTxsExctd": [185_000, 10],
        }
    )
    parsed = parse_nse_bhavcopy_df(udiff_raw, trade_date=date(2024, 7, 8))
    # Non-equity series (GS) filtered out, EQ retained with permanent ISIN security_id
    assert len(parsed) == 1
    assert parsed["security_id"].iloc[0] == "INE002A01018"
    assert parsed["symbol"].iloc[0] == "RELIANCE"
    assert parsed["close"].iloc[0] == pytest.approx(3202.5)


def test_local_vendor_adapter_incremental_ingestion(tmp_path: Path) -> None:
    import_dir = tmp_path / "vendor_in"
    import_dir.mkdir()
    df = pd.DataFrame(
        {
            "date": [date(2024, 7, 1), date(2024, 7, 2)],
            "symbol": ["TCS", "TCS"],
            "isin": ["INE467B01029", "INE467B01029"],
            "open": [3900.0, 3920.0],
            "high": [3950.0, 3960.0],
            "low": [3890.0, 3910.0],
            "close": [3930.0, 3955.0],
            "volume": [1_500_000.0, 1_400_000.0],
        }
    )
    df.to_csv(import_dir / "prowess_export.csv", index=False)

    store = MarketDataStore(tmp_path / "raw", tmp_path / "proc", tmp_path / "proc" / "m.duckdb")
    adapter = LocalVendorAdapter(store=store, import_dir=import_dir, provider_label="cmie_prowess")
    r1 = adapter.ingest(date(2024, 7, 1), date(2024, 7, 5), incremental=True)
    assert r1.fetched_days == 2
    assert r1.skipped_cached_days == 0
    assert r1.survivorship_bias_free is True

    # Re-running with incremental=True skips cached immutable raw partitions
    r2 = adapter.ingest(date(2024, 7, 1), date(2024, 7, 5), incremental=True)
    assert r2.fetched_days == 0
    assert r2.skipped_cached_days == 2
