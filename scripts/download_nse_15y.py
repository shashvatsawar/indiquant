"""Network-only acquisition script for ~15 years (2012–2026) of official NSE market data.

Downloads and caches locally (zero modification of raw payloads):
1. Official Nifty 50 TRI & Nifty 500 TRI daily series (2012–2026) from `niftyindices.com`
2. Official NSE Equity Corporate Actions filings (2012–2026) from `nseindia.com`
3. Official NSE Reference CSVs (`EQUITY_L.csv`, `symbolchange.csv`, `delisted.csv`, `ind_nifty500list.csv`)
4. Official Daily NSE Capital Market Bhavcopies (2012-01-02 to 2026-12-04: Legacy CM + UDiFF) from `nsearchives.nseindia.com`
"""

from __future__ import annotations

import asyncio
import time
from datetime import date

from indiquant.config import load_platform_config
from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.ingestion.nifty_tri import fetch_nifty_tri_history
from indiquant.data.ingestion.nse_corporate_actions import (
    fetch_nse_corporate_actions_range,
    load_nse_reference_csvs,
)
from indiquant.data.ingestion.nse_udiff import NSEUDiFFAdapter
from indiquant.data.storage import MarketDataStore


async def download_all_bhavcopies(adapter: NSEUDiFFAdapter, all_dates: list[date]) -> tuple[int, int, list[date]]:
    """Download in 500-day chunks with clear progress logs."""
    chunk_size = 500
    total_fetched = 0
    total_cached = 0
    all_failed: list[date] = []
    t0 = time.monotonic()

    for i in range(0, len(all_dates), chunk_size):
        sub = all_dates[i : i + chunk_size]
        f, c, bad = await adapter.download_zips_async(sub, max_concurrency=10)
        total_fetched += f
        total_cached += c
        all_failed.extend(bad)
        elapsed = time.monotonic() - t0
        done = min(i + chunk_size, len(all_dates))
        print(
            f"  [Bhavcopy progress] {done}/{len(all_dates)} sessions processed "
            f"(fetched={total_fetched}, cached={total_cached}, failed_or_404={len(all_failed)}, elapsed={elapsed:.1f}s)",
            flush=True,
        )

    # Retry any transient failures once with lower concurrency
    if all_failed:
        print(f"  [Retry pass] Retrying {len(all_failed)} missed dates with concurrency=3...", flush=True)
        f2, _, still_failed = await adapter.download_zips_async(all_failed, max_concurrency=3)
        total_fetched += f2
        all_failed = still_failed

    return total_fetched, total_cached, all_failed


def main() -> None:
    cfg = load_platform_config()
    cfg.paths.ensure_directories()

    start_year = 2012
    end_year = 2026

    tri_cache = cfg.paths.raw_dir / "_nifty_tri_cache"
    ca_cache = cfg.paths.raw_dir / "_nse_ca_cache"
    ref_cache = cfg.paths.raw_dir / "_nse_ref_cache"

    print("Step 1/4: Fetching official NIFTY 50 TRI & NIFTY 500 TRI (2012–2026)...", flush=True)
    n50_df = fetch_nifty_tri_history("NIFTY 50", start_year, end_year, tri_cache)
    n500_df = fetch_nifty_tri_history("NIFTY 500", start_year, end_year, tri_cache)
    print(
        f"  NIFTY 50 TRI: {len(n50_df)} days ({n50_df['date'].min()} -> {n50_df['date'].max()})\n"
        f"  NIFTY 500 TRI: {len(n500_df)} days ({n500_df['date'].min()} -> {n500_df['date'].max()})",
        flush=True,
    )

    print("Step 2/4: Fetching official NSE Corporate Actions (2012–2026)...", flush=True)
    ca_rows = fetch_nse_corporate_actions_range(start_year, end_year, ca_cache)
    print(f"  Downloaded {len(ca_rows):,} raw corporate action records.", flush=True)

    print("Step 3/4: Fetching official NSE Reference CSVs (EQUITY_L, symbolchange, delisted, ind_nifty500list)...", flush=True)
    refs = load_nse_reference_csvs(ref_cache, download_if_missing=True)
    for k, df in refs.items():
        print(f"  {k}: {len(df):,} rows", flush=True)

    # Derive ground-truth NSE trading dates from official Nifty 50 & Nifty 500 TRI series
    observed_tri_dates = sorted(set(n50_df["date"].tolist()) | set(n500_df["date"].tolist()))
    observed_tri_dates = [d for d in observed_tri_dates if date(2012, 1, 1) <= d <= date(2026, 12, 6)]
    print(f"Step 4/4: Downloading {len(observed_tri_dates)} daily NSE Bhavcopy ZIPs (2012–2026)...", flush=True)

    store = MarketDataStore(cfg.paths.raw_dir, cfg.paths.processed_dir, cfg.paths.duckdb_path)
    adapter = NSEUDiFFAdapter(store=store, calendar=NSETradingCalendar(extra_holidays=[]))

    fetched, cached, failed = asyncio.run(download_all_bhavcopies(adapter, observed_tri_dates))
    print(
        f"\nAcquisition Summary:\n"
        f"  Target NSE sessions: {len(observed_tri_dates)}\n"
        f"  Newly fetched ZIPs:  {fetched}\n"
        f"  Already cached ZIPs: {cached}\n"
        f"  Missing/404 dates:   {len(failed)} -> {failed[:15]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
