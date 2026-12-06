"""Official NSE UDiFF & Legacy Capital Market Bhavcopy Ingestion Adapter.

Supports:
- Direct download of official NSE UDiFF daily bhavcopies (Jul 2024+)
- Legacy CM bhavcopy CSV layout parsing
- Retries with exponential backoff (tenacity), rate limiting, raw ZIP caching, incremental updates
- Preserves ISIN and raw unadjusted prices for survivorship-bias-free research
"""

from __future__ import annotations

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

# Official NSE UDiFF CM Bhavcopy column mapping -> IndiQuant canonical raw schema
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
        # Keep Equity (EQ, BE, BZ) series for Indian cash equity research
        renamed = renamed[renamed["series"].isin(["EQ", "BE", "BZ"])].copy()

    renamed["date"] = trade_date
    renamed["symbol"] = renamed["symbol"].astype(str).str.strip()
    if "isin" not in renamed.columns:
        renamed["isin"] = "UNKNOWN_" + renamed["symbol"]
    else:
        renamed["isin"] = renamed["isin"].astype(str).str.strip()

    # Permanent security_id anchored on ISIN (survives symbol changes)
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
    """Fetches official NSE Capital Market UDiFF Bhavcopy archives."""

    provider_name = "nse_udiff"
    survivorship_bias_free = True

    def __init__(
        self,
        store: MarketDataStore,
        calendar: NSETradingCalendar | None = None,
        base_url: str = "https://nsearchives.nseindia.com/content/cm",
        rate_limit_seconds: float = 1.0,
        timeout_seconds: float = 20.0,
    ) -> None:
        super().__init__(store=store, calendar=calendar, rate_limit_seconds=rate_limit_seconds)
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Referer": "https://www.nseindia.com/",
        }

    def build_udiff_url(self, d: date) -> str:
        ymd = d.strftime("%Y%m%d")
        return f"{self.base_url}/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
        reraise=True,
    )
    def _download_zip(self, url: str) -> bytes:
        self._respect_rate_limit()
        with httpx.Client(headers=self._headers, timeout=self.timeout_seconds, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.content

    def fetch_day(self, d: date) -> pd.DataFrame:
        """Download (or load from local cache) and parse a single day's NSE UDiFF Bhavcopy."""
        cache_zip = self.cache_dir / f"bhav_{d.strftime('%Y%m%d')}.csv.zip"
        if cache_zip.exists():
            raw_bytes = cache_zip.read_bytes()
        else:
            url = self.build_udiff_url(d)
            raw_bytes = self._download_zip(url)
            cache_zip.write_bytes(raw_bytes)

        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as fh:
                raw_df = pd.read_csv(fh)
        return parse_nse_bhavcopy_df(raw_df, trade_date=d, source=self.provider_name)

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
