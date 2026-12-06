"""Local / Licensed Vendor File Ingestion Adapter (CMIE ProwessDx, DotEx, Norgate, TrueData CSV/Parquet)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.ingestion.base import BaseDataAdapter, IngestionResult
from indiquant.data.storage import MarketDataStore
from indiquant.logging_utils import get_logger

logger = get_logger(__name__)


class LocalVendorAdapter(BaseDataAdapter):
    """Ingests licensed vendor CSV/Parquet exports into immutable raw storage."""

    provider_name = "local_vendor"
    survivorship_bias_free = True

    def __init__(
        self,
        store: MarketDataStore,
        import_dir: Path,
        calendar: NSETradingCalendar | None = None,
        survivorship_bias_free: bool = True,
        provider_label: str = "local_vendor",
    ) -> None:
        self.provider_name = provider_label
        self.survivorship_bias_free = survivorship_bias_free
        super().__init__(store=store, calendar=calendar, rate_limit_seconds=0.0)
        self.import_dir = Path(import_dir)

    def ingest(
        self,
        start_date: date,
        end_date: date,
        symbols: list[str] | None = None,
        incremental: bool = True,
        **kwargs: Any,
    ) -> IngestionResult:
        files = sorted(list(self.import_dir.glob("*.parquet")) + list(self.import_dir.glob("*.csv")))
        if not files:
            return IngestionResult(
                provider=self.provider_name,
                start_date=start_date,
                end_date=end_date,
                fetched_days=0,
                skipped_cached_days=0,
                warnings=[f"No CSV/Parquet files found in {self.import_dir}"],
                survivorship_bias_free=self.survivorship_bias_free,
            )

        frames: list[pd.DataFrame] = []
        for f in files:
            df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            frames.append(df)

        all_df = pd.concat(frames, ignore_index=True)
        all_df["date"] = pd.to_datetime(all_df["date"]).dt.date
        all_df = all_df[(all_df["date"] >= start_date) & (all_df["date"] <= end_date)]
        if symbols:
            all_df = all_df[all_df["symbol"].isin(symbols)]
        if "security_id" not in all_df.columns:
            all_df["security_id"] = all_df.get("isin", all_df["symbol"])
        if "source" not in all_df.columns:
            all_df["source"] = self.provider_name

        fetched = 0
        skipped = 0
        total_rows = 0
        for dt, grp in all_df.groupby("date"):
            pkey = dt.strftime("%Y-%m-%d")
            if incremental and self._partition_exists(pkey):
                skipped += 1
                continue
            self.store.write_raw_snapshot(grp, provider=self.provider_name, partition_key=pkey)
            fetched += 1
            total_rows += len(grp)

        return IngestionResult(
            provider=self.provider_name,
            start_date=start_date,
            end_date=end_date,
            fetched_days=fetched,
            skipped_cached_days=skipped,
            total_rows=total_rows,
            survivorship_bias_free=self.survivorship_bias_free,
        )
