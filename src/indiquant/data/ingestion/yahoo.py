"""Yahoo Finance (.NS) Ingestion Adapter.

CRITICAL SCIENTIFIC CAVEAT:
Yahoo Finance omits delisted Indian equities and has inconsistent Indian bonus/rights adjustments.
Every dataset ingested via YahooFinanceAdapter is permanently tagged `survivorship_bias_free=False`
so it can NEVER masquerade as survivorship-bias-free investment-grade data.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.ingestion.base import BaseDataAdapter, IngestionResult
from indiquant.data.storage import MarketDataStore
from indiquant.logging_utils import get_logger

logger = get_logger(__name__)


class YahooFinanceAdapter(BaseDataAdapter):
    """Optional supplementary adapter for Yahoo Finance NSE tickers (.NS)."""

    provider_name = "yahoo_finance"
    survivorship_bias_free = False

    def __init__(
        self,
        store: MarketDataStore,
        calendar: NSETradingCalendar | None = None,
        suffix: str = ".NS",
        rate_limit_seconds: float = 0.5,
    ) -> None:
        super().__init__(store=store, calendar=calendar, rate_limit_seconds=rate_limit_seconds)
        self.suffix = suffix

    def ingest(
        self,
        start_date: date,
        end_date: date,
        symbols: list[str] | None = None,
        incremental: bool = True,
        **kwargs: Any,
    ) -> IngestionResult:
        if not symbols:
            raise ValueError("YahooFinanceAdapter requires an explicit list of NSE symbols.")

        import yfinance as yf

        warnings = [
            "SURVIVORSHIP BIAS WARNING: Yahoo Finance excludes delisted NSE equities. "
            "Do NOT use solely for investment-grade historical strategy approval."
        ]
        frames: list[pd.DataFrame] = []
        end_plus_one = (end_date + timedelta(days=1)).isoformat()

        for sym in symbols:
            self._respect_rate_limit()
            yf_ticker = sym if sym.endswith(self.suffix) else f"{sym}{self.suffix}"
            try:
                hist = yf.download(
                    yf_ticker,
                    start=start_date.isoformat(),
                    end=end_plus_one,
                    auto_adjust=False,
                    progress=False,
                )
                if hist is None or hist.empty:
                    warnings.append(f"No data returned for {yf_ticker}")
                    continue
                if isinstance(hist.columns, pd.MultiIndex):
                    hist.columns = hist.columns.get_level_values(0)
                hist = hist.reset_index()
                hist["date"] = pd.to_datetime(hist["Date"]).dt.date
                clean = pd.DataFrame(
                    {
                        "date": hist["date"],
                        "security_id": sym,
                        "symbol": sym,
                        "isin": f"YF_{sym}",
                        "series": "EQ",
                        "open": hist["Open"].astype(float),
                        "high": hist["High"].astype(float),
                        "low": hist["Low"].astype(float),
                        "close": hist["Close"].astype(float),
                        "prev_close": hist["Close"].shift(1).astype(float),
                        "volume": hist["Volume"].astype(float),
                        "turnover": (hist["Close"] * hist["Volume"]).astype(float),
                        "trades": 0.0,
                        "source": self.provider_name,
                    }
                )
                frames.append(clean)
            except Exception as exc:
                warnings.append(f"Error fetching {yf_ticker}: {exc}")

        if not frames:
            return IngestionResult(
                provider=self.provider_name,
                start_date=start_date,
                end_date=end_date,
                fetched_days=0,
                skipped_cached_days=0,
                warnings=warnings,
                survivorship_bias_free=False,
            )

        all_df = pd.concat(frames, ignore_index=True)
        fetched = 0
        skipped = 0
        for dt, grp in all_df.groupby("date"):
            pkey = dt.strftime("%Y-%m-%d")
            if incremental and self._partition_exists(pkey):
                skipped += 1
                continue
            self.store.write_raw_snapshot(grp, provider=self.provider_name, partition_key=pkey)
            fetched += 1

        return IngestionResult(
            provider=self.provider_name,
            start_date=start_date,
            end_date=end_date,
            fetched_days=fetched,
            skipped_cached_days=skipped,
            total_rows=len(all_df),
            survivorship_bias_free=False,
            warnings=warnings,
        )
