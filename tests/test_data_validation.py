"""Unit tests for the 12-check Data Validation Engine & Investment-Grade Approval Gate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.validation import DataValidationEngine


def _clean_bars(cal: NSETradingCalendar) -> pd.DataFrame:
    days = cal.trading_days(date(2024, 1, 1), date(2024, 2, 15))
    return pd.DataFrame(
        {
            "date": days,
            "security_id": ["INE001"] * len(days),
            "symbol": ["INFY"] * len(days),
            "open": [1500.0 + i for i in range(len(days))],
            "high": [1510.0 + i for i in range(len(days))],
            "low": [1490.0 + i for i in range(len(days))],
            "close": [1505.0 + i for i in range(len(days))],
            "adj_close": [1505.0 + i for i in range(len(days))],
            "volume": [200_000.0] * len(days),
        }
    )


def test_clean_dataset_passes_all_checks_and_ignores_nse_holidays(tmp_path: Path) -> None:
    cal = NSETradingCalendar()
    df = _clean_bars(cal)
    # Jan 26, 2024 (Republic Day) is absent from df — must NOT be flagged as missing!
    assert date(2024, 1, 26) not in set(df["date"])

    engine = DataValidationEngine(calendar=cal)
    report = engine.validate(
        df=df,
        dataset_id="clean_nse_2024",
        source_provider="nse_udiff",
        survivorship_bias_free=True,
    )
    assert report.approved_for_investment_grade is True
    assert report.coverage_pct == 100.0
    assert len(report.critical_failures) == 0

    j_path, m_path = report.save(tmp_path)
    assert j_path.exists() and m_path.exists()
    assert "APPROVED" in m_path.read_text(encoding="utf-8")


def test_validation_catches_critical_defects_and_blocks_approval() -> None:
    cal = NSETradingCalendar()
    df = _clean_bars(cal)

    # Inject multiple critical defects:
    # 1. Invalid OHLC (high < low)
    df.loc[2, "high"] = 1400.0
    # 2. Missing OHLCV (NaN close)
    df.loc[3, "close"] = np.nan
    # 3. Negative volume
    df.loc[4, "volume"] = -10.0
    # 4. Duplicate candle
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    # 5. Holiday bar (Republic Day Jan 26, 2024)
    holiday_row = df.iloc[[0]].copy()
    holiday_row["date"] = date(2024, 1, 26)
    df = pd.concat([df, holiday_row], ignore_index=True)

    engine = DataValidationEngine(calendar=cal)
    report = engine.validate(
        df=df,
        dataset_id="corrupted_ds",
        source_provider="yahoo_finance",
        survivorship_bias_free=False,
    )
    assert report.approved_for_investment_grade is False
    failed_names = {c.check_name for c in report.checks if not c.passed}
    assert "invalid_ohlc_relationships" in failed_names
    assert "missing_ohlcv_values" in failed_names
    assert "negative_prices_or_volumes" in failed_names
    assert "duplicate_candles" in failed_names
    assert "incorrect_timestamps" in failed_names
    assert "survivorship_bias_audit" in failed_names


def test_validation_catches_stale_prices_and_cross_source_mismatch() -> None:
    cal = NSETradingCalendar()
    df = _clean_bars(cal)
    # Inject 6 consecutive stale flat-price zero-volume days
    for idx in range(5, 11):
        df.loc[idx, ["open", "high", "low", "close", "adj_close", "volume"]] = [1500.0, 1500.0, 1500.0, 1500.0, 1500.0, 0.0]

    ref = _clean_bars(cal)
    ref.loc[0, "close"] = 1600.0  # >6% divergence from primary

    engine = DataValidationEngine(calendar=cal, stale_price_consecutive_days=5)
    report = engine.validate(
        df=df,
        dataset_id="cross_check_ds",
        source_provider="nse_udiff",
        survivorship_bias_free=True,
        reference_df=ref,
    )
    by_name = {c.check_name: c for c in report.checks}
    assert not by_name["stale_prices"].passed
    assert not by_name["cross_source_inconsistencies"].passed
    assert report.approved_for_investment_grade is False
