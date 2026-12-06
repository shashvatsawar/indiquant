"""Official NSE UDiFF & Legacy Capital Market Bhavcopy Ingestion Adapter.

Supports continuous 15-year+ NSE historical ingestion:
- Legacy CM Bhavcopy archives (pre-2024-07-08):
    `https://nsearchives.nseindia.com/content/historical/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip`
- UDiFF Common Bhavcopy archives (2024-07-08 onward):
    `https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip`
- Polite async batch downloading with concurrency cap, retries, raw ZIP caching, and yearly Parquet partitions.
"""

from __future__ import annotations

import asyncio
import io
import zipfile
from datetime import date
from typing import Any

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.ingestion.base import BaseDataAdapter, IngestionResult
from indiquant.data.storage import MarketDataStore
from indiquant.logging_utils import get_logger

logger = get_logger(__name__)

UDIFF_CUTOFF_DATE = date(2024, 7, 8)

UDIFF_COL_MAP = {
    "TradDt": "date",
    "TckrSymb": "symbol",
    "ISIN": "isin",
    "SctySrs": "series",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "PrvsClsgPric": "prev_close",
    "TtlTradgVol": "volume",
    "TtlTrfVal": "turnover",
    "TtlNbOfTxsExctd": "trades",
}

LEGACY_CM_COL_MAP = {
    "TIMESTAMP": "date",
    "SYMBOL": "symbol",
    "ISIN": "isin",
    "SERIES": "series",
    "OPEN": "open",
    "HIGH": "high",
    "LOW": "low",
    "CLOSE": "close",
    "PREVCLOSE": "prev_close",
    "TOTTRDQTY": "volume",
    "TOTTRDVAL": "turnover",
    "TOTALTRADES": "trades",
}


def parse_nse_bhavcopy_df(raw_df: pd.DataFrame, trade_date: date, source: str = "nse_udiff") -> pd.DataFrame:
    """Normalize either NSE UDiFF or legacy CM bhavcopy DataFrame into canonical raw schema."""
    cols = {c.strip(): c for c in raw_df.columns}
    df = raw_df.rename(columns={v: k for k, v in cols.items()})

    if "TckrSymb" in df.columns:
        mapping = UDIFF_COL_MAP
    elif "SYMBOL" in df.columns:
        mapping = LEGACY_CM_COL_MAP
    else:
        raise ValueError(f"Unrecognized NSE Bhavcopy format; columns: {list(df.columns)[:12]}")

    renamed = df.rename(columns=mapping)
    if "series" in renamed.columns:
        renamed["series"] = renamed["series"].astype(str).str.strip()
        renamed = renamed[renamed["series"].isin(["EQ", "BE", "BZ"])].copy()

    renamed["date"] = trade_date
    renamed["symbol"] = renamed["symbol"].astype(str).str.strip()
    if "isin" not in renamed.columns:
        renamed["isin"] = "UNKNOWN_" + renamed["symbol"]
    else:
        renamed["isin"] = renamed["isin"].astype(str).str.strip()
        # Filter out malformed/missing ISIN rows or debt instruments with IN00...
        renamed = renamed[renamed["isin"].str.startswith("INE", na=False)].copy()

    # Deduplicate rare case where an ISIN has both EQ and BE rows on same date (prefer EQ)
    if not renamed.empty:
        series_prio = renamed["series"].map({"EQ": 0, "BE": 1, "BZ": 2}).fillna(9)
        renamed = (
            renamed.assign(_prio=series_prio)
            .sort_values("_prio")
            .drop_duplicates(subset=["isin"], keep="first")
            .drop(columns=["_prio"])
        )

    renamed["security_id"] = renamed["isin"]
    for num_col in ("open", "high", "low", "close", "prev_close", "volume", "turnover", "trades"):
        if num_col not in renamed.columns:
            renamed[num_col] = 0.0
        renamed[num_col] = pd.to_numeric(renamed[num_col], errors="coerce")

    renamed["source"] = source
    out_cols = [
        "date", "security_id", "symbol", "isin", "series",
        "open", "high", "low", "close", "prev_close",
        "volume", "turnover", "trades", "source",
    ]
    return renamed[out_cols].reset_index(drop=True)


class NSEUDiFFAdapter(BaseDataAdapter):
    """Fetches official NSE Capital Market Bhavcopy archives (2012–present: Legacy CM + UDiFF)."""

    provider_name = "nse_udiff"
    survivorship_bias_free = True

    def __init__(
        self,
        store: MarketDataStore,
        calendar: NSETradingCalendar | None = None,
        archive_root: str = "https://nsearchives.nseindia.com/content",
        rate_limit_seconds: float = 0.2,
        timeout_seconds: float = 25.0,
    ) -> None:
        super().__init__(store=store, calendar=calendar, rate_limit_seconds=rate_limit_seconds)
        self.archive_root = archive_root.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Referer": "https://www.nseindia.com/",
        }

    def build_bhavcopy_url(self, d: date) -> str:
        if d >= UDIFF_CUTOFF_DATE:
            ymd = d.strftime("%Y%m%d")
            return f"{self.archive_root}/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
        mon = d.strftime("%b").upper()
        dd = d.strftime("%d")
        yyyy = d.strftime("%Y")
        return f"{self.archive_root}/historical/EQUITIES/{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip"

    def build_udiff_url(self, d: date) -> str:
        return self.build_bhavcopy_url(d)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((httpx.TransportError, httpx.TimeoutException)),
        reraise=True,
    )
    def _download_zip(self, url: str) -> bytes:
        self._respect_rate_limit()
        with httpx.Client(headers=self._headers, timeout=self.timeout_seconds, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.content

    def parse_cached_zip(self, d: date) -> pd.DataFrame | None:
        cache_zip = self.cache_dir / f"bhav_{d.strftime('%Y%m%d')}.csv.zip"
        if not cache_zip.exists():
            return None
        with zipfile.ZipFile(io.BytesIO(cache_zip.read_bytes())) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as fh:
                raw_df = pd.read_csv(fh)
        return parse_nse_bhavcopy_df(raw_df, trade_date=d, source=self.provider_name)

    def fetch_day(self, d: date) -> pd.DataFrame:
        cache_zip = self.cache_dir / f"bhav_{d.strftime('%Y%m%d')}.csv.zip"
        if not cache_zip.exists():
            raw_bytes = self._download_zip(self.build_bhavcopy_url(d))
            cache_zip.write_bytes(raw_bytes)
        df = self.parse_cached_zip(d)
        assert df is not None
        return df

    async def download_zips_async(
        self,
        trading_dates: list[date],
        max_concurrency: int = 8,
    ) -> tuple[int, int, list[date]]:
        """Download missing Bhavcopy ZIPs concurrently into local cache_dir (network-only step)."""
        to_fetch = [
            d for d in trading_dates
            if not (self.cache_dir / f"bhav_{d.strftime('%Y%m%d')}.csv.zip").exists()
        ]
        skipped_cached = len(trading_dates) - len(to_fetch)
        if not to_fetch:
            return 0, skipped_cached, []

        sem = asyncio.Semaphore(max_concurrency)
        fetched = 0
        failed: list[date] = []

        limits = httpx.Limits(max_connections=max_concurrency + 2, max_keepalive_connections=max_concurrency)
        async with httpx.AsyncClient(
            headers=self._headers,
            timeout=self.timeout_seconds,
            follow_redirects=True,
            limits=limits,
        ) as client:

            async def _fetch_one(d: date) -> bool:
                url = self.build_bhavcopy_url(d)
                out_file = self.cache_dir / f"bhav_{d.strftime('%Y%m%d')}.csv.zip"
                async with sem:
                    for attempt in range(3):
                        try:
                            resp = await client.get(url)
                            if resp.status_code == 200 and len(resp.content) > 200:
                                out_file.write_bytes(resp.content)
                                return True
                            if resp.status_code == 404:
                                return False
                        except Exception:
                            await asyncio.sleep(0.5 * (attempt + 1))
                    return False

            results = await asyncio.gather(*[_fetch_one(d) for d in to_fetch])
            for d, ok in zip(to_fetch, results, strict=True):
                if ok:
                    fetched += 1
                else:
                    failed.append(d)

        return fetched, skipped_cached, failed

    def build_yearly_raw_partitions_from_cache(
        self,
        trading_dates: list[date],
        allow_overwrite: bool = False,
    ) -> int:
        """Parse cached daily ZIPs offline and persist yearly immutable Parquet partitions."""
        by_year: dict[int, list[date]] = {}
        for d in sorted(trading_dates):
            by_year.setdefault(d.year, []).append(d)

        total_rows = 0
        for yr, dates in sorted(by_year.items()):
            pkey = f"year_{yr}"
            if self._partition_exists(pkey) and not allow_overwrite:
                existing = pd.read_parquet(self.store.raw_dir / self.provider_name / f"{pkey}.parquet")
                total_rows += len(existing)
                continue
            frames: list[pd.DataFrame] = []
            for d in dates:
                parsed = self.parse_cached_zip(d)
                if parsed is not None and not parsed.empty:
                    frames.append(parsed)
            if frames:
                yr_df = pd.concat(frames, ignore_index=True)
                self.store.write_raw_snapshot(
                    yr_df,
                    provider=self.provider_name,
                    partition_key=pkey,
                    allow_overwrite=allow_overwrite,
                )
                total_rows += len(yr_df)
        return total_rows

    def ingest(
        self,
        start_date: date,
        end_date: date,
        symbols: list[str] | None = None,
        incremental: bool = True,
        **kwargs: Any,
    ) -> IngestionResult:
        trading_days = self.calendar.trading_days(start_date, end_date)
        fetched = 0
        skipped = 0
        failed: list[date] = []
        total_rows = 0

        for d in trading_days:
            pkey = d.strftime("%Y-%m-%d")
            if incremental and self._partition_exists(pkey):
                skipped += 1
                continue
            try:
                day_df = self.fetch_day(d)
                if symbols:
                    day_df = day_df[day_df["symbol"].isin(symbols)].copy()
                if not day_df.empty:
                    self.store.write_raw_snapshot(day_df, provider=self.provider_name, partition_key=pkey)
                    total_rows += len(day_df)
                    fetched += 1
            except Exception as exc:
                logger.warning("Failed to ingest NSE Bhavcopy", extra={"date": str(d), "error": str(exc)})
                failed.append(d)

        return IngestionResult(
            provider=self.provider_name,
            start_date=start_date,
            end_date=end_date,
            fetched_days=fetched,
            skipped_cached_days=skipped,
            failed_days=failed,
            total_rows=total_rows,
            survivorship_bias_free=True,
        )
