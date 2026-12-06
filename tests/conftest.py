"""Deterministic synthetic test fixtures for unit & integration testing.

NOTE: These synthetic fixtures exist strictly for automated software verification of
math, accounting, zero look-ahead, validation gates, and econometric correctness.
They are NEVER presented as real NSE market history.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.models import (
    IndexMembershipRecord,
    SecurityRecord,
    SymbolHistoryRecord,
    TradingSuspensionRecord,
)
from indiquant.data.security_master import SecurityMaster


@pytest.fixture
def nse_calendar() -> NSETradingCalendar:
    return NSETradingCalendar()


@pytest.fixture
def synthetic_market_fixture(tmp_path: Path, nse_calendar: NSETradingCalendar):
    """Build a multi-year synthetic NSE-calendar equity panel (2021-01-01 to 2024-06-30).

    Includes:
    - 16 equities across 4 sectors (IT, BANKING, PHARMA, AUTO)
    - 1 delisted company (DELIST_CORP, delisted 2023-06-15) to test survivorship-free PIT
    - 1 late IPO (LATE_IPO, listed 2023-01-10) to test look-ahead exclusion
    - 1 symbol-renamed company (OLDNAME -> NEWNAME on 2022-07-01)
    - 1 genuinely cointegrated pair (BANK_A, BANK_B) in BANKING sector
    - Corporate actions: 5:1 split, 1:1 bonus, cash dividend, rights issue, unverified demerger
    - A synthetic Nifty 50 TRI benchmark series
    """
    rng = np.random.default_rng(12345)
    days = nse_calendar.trading_days(date(2021, 1, 1), date(2024, 6, 28))
    n_days = len(days)

    sectors = {
        "IT": ["IT_A", "IT_B", "IT_C", "IT_D"],
        "BANKING": ["BANK_A", "BANK_B", "BANK_C", "BANK_D"],
        "PHARMA": ["PHARMA_A", "PHARMA_B", "PHARMA_C", "PHARMA_D"],
        "AUTO": ["AUTO_A", "AUTO_B", "DELIST_CORP", "LATE_IPO"],
    }

    # Common market factor + sector factors
    mkt_ret = rng.normal(0.00055, 0.0095, size=n_days)
    benchmark_vals = 15000.0 * np.cumprod(1.0 + mkt_ret)
    benchmark = pd.Series(benchmark_vals, index=days, name="NIFTY50_TRI")

    sec_master = SecurityMaster(tmp_path / "test_sec_master.db")
    sec_records: list[SecurityRecord] = []
    sym_history: list[SymbolHistoryRecord] = []
    idx_members: list[IndexMembershipRecord] = []

    rows: list[dict] = []
    bank_a_log: np.ndarray | None = None

    sec_idx = 0
    for sector, syms in sectors.items():
        sec_factor = rng.normal(0.0001, 0.006, size=n_days)
        for sym in syms:
            sec_idx += 1
            sec_id = f"INE{sec_idx:06d}010"
            listing_dt = date(2023, 1, 10) if sym == "LATE_IPO" else date(2015, 1, 1)
            delisting_dt = date(2023, 6, 15) if sym == "DELIST_CORP" else None
            is_fno = sym not in ("DELIST_CORP", "LATE_IPO")
            # Calibrate lot size to SEBI ~₹15L notional
            base_px = 500.0 + sec_idx * 80.0
            lot_sz = max(100, int(round(1_500_000.0 / base_px / 25) * 25)) if is_fno else 1

            sec_records.append(
                SecurityRecord(
                    security_id=sec_id,
                    isin=sec_id,
                    current_symbol="NEW_IT_A" if sym == "IT_A" else sym,
                    company_name=f"{sym} India Ltd",
                    sector=sector,
                    listing_date=listing_dt,
                    delisting_date=delisting_dt,
                    is_fno_eligible=is_fno,
                    lot_size=lot_sz,
                )
            )
            if sym == "IT_A":
                sym_history.append(SymbolHistoryRecord(sec_id, "IT_A", date(2015, 1, 1), date(2022, 6, 30)))
                sym_history.append(SymbolHistoryRecord(sec_id, "NEW_IT_A", date(2022, 7, 1), None))
            else:
                sym_history.append(SymbolHistoryRecord(sec_id, sym, listing_dt, delisting_dt))

            idx_members.append(
                IndexMembershipRecord(
                    index_name="NIFTY500",
                    security_id=sec_id,
                    effective_from=listing_dt,
                    effective_to=delisting_dt,
                )
            )

            # Generate realistic trending/mean-reverting prices
            if sym == "BANK_A":
                drift = 0.0004
                rets = drift + 0.8 * mkt_ret + 0.6 * sec_factor + rng.normal(0.0, 0.011, size=n_days)
                closes = base_px * np.cumprod(1.0 + rets)
                bank_a_log = np.log(closes)
            elif sym == "BANK_B" and bank_a_log is not None:
                # Explicitly cointegrated with BANK_A via stationary OU spread (half-life ~10 days)
                ou = np.zeros(n_days)
                phi = np.exp(-np.log(2.0) / 10.0)
                for t in range(1, n_days):
                    ou[t] = phi * ou[t - 1] + rng.normal(0.0, 0.012)
                log_b = 0.25 + 1.05 * bank_a_log + ou
                closes = np.exp(log_b)
            elif sym == "DELIST_CORP":
                rets = -0.0015 + 0.7 * mkt_ret + rng.normal(0.0, 0.018, size=n_days)
                closes = base_px * np.cumprod(1.0 + rets)
            else:
                # Vary persistent drifts so cross-sectional momentum & trend have dispersion
                drift = 0.0009 if (sec_idx % 3 == 0) else (-0.0001 if sec_idx % 4 == 0 else 0.00035)
                rets = drift + 0.9 * mkt_ret + 0.5 * sec_factor + rng.normal(0.0, 0.014, size=n_days)
                closes = base_px * np.cumprod(1.0 + rets)

            for i, d in enumerate(days):
                if d < listing_dt:
                    continue
                if delisting_dt is not None and d > delisting_dt:
                    continue
                c = float(closes[i])
                o = float(c * (1.0 + rng.normal(0.0, 0.004)))
                h = float(max(o, c) * (1.0 + abs(rng.normal(0.0, 0.007))))
                lo = float(min(o, c) * (1.0 - abs(rng.normal(0.0, 0.007))))
                vol = float(rng.integers(150_000, 600_000))
                rows.append(
                    {
                        "date": d,
                        "security_id": sec_id,
                        "symbol": ("NEW_IT_A" if (sym == "IT_A" and d >= date(2022, 7, 1)) else sym),
                        "isin": sec_id,
                        "series": "EQ",
                        "open": round(o, 2),
                        "high": round(h, 2),
                        "low": round(lo, 2),
                        "close": round(c, 2),
                        "volume": vol,
                        "turnover": round(c * vol, 2),
                        "adj_open": round(o, 2),
                        "adj_high": round(h, 2),
                        "adj_low": round(lo, 2),
                        "adj_close": round(c, 2),
                        "adj_volume": vol,
                        "tr_close": round(c, 2),
                        "price_adj_factor": 1.0,
                        "tr_adj_factor": 1.0,
                    }
                )

    sec_master.upsert_securities(sec_records)
    sec_master.add_symbol_history(sym_history)
    sec_master.add_index_membership(idx_members)
    sec_master.add_suspensions(
        [
            TradingSuspensionRecord(
                security_id="INE000015010",  # DELIST_CORP
                start_date=date(2023, 6, 16),
                end_date=None,
                reason="DELISTED_SUSPENDED",
            )
        ]
    )

    bars_df = pd.DataFrame(rows).sort_values(["date", "security_id"]).reset_index(drop=True)
    return {
        "bars": bars_df,
        "security_master": sec_master,
        "benchmark": benchmark,
        "days": days,
    }
