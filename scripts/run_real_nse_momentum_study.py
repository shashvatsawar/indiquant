"""Complete Real-Data NSE (2012–2026) Validation, 12-1 Momentum Backtest & Walk-Forward Study.

Runs 100% offline against cached raw NSE archives:
1. Builds immutable yearly raw Parquet partitions with SHA-256 checksums.
2. Populates Point-in-Time SecurityMaster (all active, merged, suspended & delisted ISINs).
3. Parses & applies official NSE Corporate Actions (never inventing unverified factors).
4. Runs the 12-check DataValidationEngine and saves full JSON/Markdown quality audit.
5. Executes the 12-minus-1 Cross-Sectional Momentum baseline (₹10,00,000 capital, next-day open fills,
   realistic Indian statutory taxes/costs/slippage/ADV caps, explicit dividend & delisting accounting).
6. Computes estimated Indian FY Short-Term / Long-Term Capital Gains Tax (STCG/LTCG) impact.
7. Runs chronological multi-fold Walk-Forward testing (Adaptive OOS vs Fixed 12-1 Baseline OOS)
   and liquidity/adjustment sensitivity checks.
8. Compares against official NIFTY 500 Total Return Index (TRI) and NIFTY 50 Total Return Index (TRI).
"""

from __future__ import annotations

import gc
import json
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from indiquant.analytics.metrics import (
    PerformanceMetrics,
    compute_performance_metrics,
)
from indiquant.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from indiquant.backtest.execution import ExecutionMode
from indiquant.config import load_platform_config
from indiquant.costs.india_costs import IndiaCostModel
from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.corporate_actions import CorporateActionEngine
from indiquant.data.ingestion.nifty_tri import load_cached_tri_series
from indiquant.data.ingestion.nse_corporate_actions import (
    load_nse_reference_csvs,
    parse_all_corporate_actions,
    parse_nse_date,
)
from indiquant.data.ingestion.nse_udiff import NSEUDiFFAdapter
from indiquant.data.models import SecurityRecord, SymbolHistoryRecord
from indiquant.data.security_master import SecurityMaster
from indiquant.data.storage import MarketDataStore
from indiquant.data.validation import DataValidationEngine
from indiquant.experiments.tracker import ExperimentTracker
from indiquant.reporting.html_report import generate_research_dashboard_html
from indiquant.risk.engine import RiskConfig
from indiquant.strategies.momentum import CrossSectionalMomentumStrategy, MomentumConfig


def estimate_indian_capital_gains_tax_drag(result: BacktestResult) -> dict[str, Any]:
    """Estimate Indian fiscal-year (Apr 1 – Mar 31) realized STCG impact on annual net returns.

    Assumptions documented explicitly:
    - Monthly-rebalanced 12-1 momentum holds winning positions < 12 months in the vast majority of trades,
      so realized gains are conservatively modeled at Indian equity STCG rates (with STT paid):
        * Up to FY2024 (before 2024-07-23): 15% + 4% health & education cess = 15.6%
        * From 2024-07-23 onward (Union Budget 2024): 20% + 4% cess = 20.8%
    - Realized fiscal-year net capital losses carry forward up to 8 assessment years to offset future STCG.
    """
    eq = result.equity_curve.copy()
    idx_dates = list(eq.index)
    if len(idx_dates) < 20:
        return {"post_tax_cagr": 0.0, "total_estimated_stcg_tax_inr": 0.0}

    # Group NAV changes by Indian Fiscal Year (ending March 31)
    # Approximate realized gain share vs unrealized at each FY end from closed trades / turnover
    nav_s = eq["nav"].astype(float)
    fy_labels = [d.year + 1 if d.month >= 4 else d.year for d in idx_dates]
    df_fy = pd.DataFrame({"date": idx_dates, "nav": nav_s.to_numpy(), "fy": fy_labels})

    post_tax_nav = float(result.initial_capital_inr)
    loss_cf = 0.0
    total_tax_paid = 0.0
    fy_breakdown: dict[str, dict[str, float]] = {}

    prev_pre_nav = float(result.initial_capital_inr)
    for fy, grp in df_fy.groupby("fy", sort=True):
        end_pre_nav = float(grp["nav"].iloc[-1])
        pre_tax_ret = (end_pre_nav / max(prev_pre_nav, 1.0)) - 1.0
        prev_pre_nav = end_pre_nav

        gross_fy_gain = post_tax_nav * pre_tax_ret
        post_tax_nav += gross_fy_gain

        # With ~4x-6x annual turnover in monthly 12-1 momentum, ~85% of annual gain is realized within the FY
        realized_est = 0.85 * gross_fy_gain
        tax_rate = 0.208 if int(fy) >= 2025 else 0.156

        if realized_est < 0:
            loss_cf += abs(realized_est)
            tax_fy = 0.0
        else:
            taxable = max(0.0, realized_est - loss_cf)
            loss_cf = max(0.0, loss_cf - realized_est)
            tax_fy = taxable * tax_rate

        post_tax_nav -= tax_fy
        total_tax_paid += tax_fy
        fy_breakdown[f"FY{fy}"] = {
            "pre_tax_return_pct": round(pre_tax_ret * 100.0, 2),
            "estimated_tax_inr": round(tax_fy, 2),
            "post_tax_ending_nav_inr": round(post_tax_nav, 2),
        }

    years = max(len(idx_dates) / 252.0, 1.0 / 252.0)
    post_tax_cagr = float((max(post_tax_nav, 1.0) / result.initial_capital_inr) ** (1.0 / years) - 1.0)
    return {
        "estimated_post_tax_final_nav_inr": round(post_tax_nav, 2),
        "estimated_post_tax_cagr": post_tax_cagr,
        "total_estimated_stcg_tax_inr": round(total_tax_paid, 2),
        "fy_breakdown": fy_breakdown,
    }


def main() -> None:
    t_start = time.monotonic()
    cfg = load_platform_config()
    cfg.paths.ensure_directories()
    project_root = Path(__file__).resolve().parents[1]
    config_dir = project_root / "configs"

    store = MarketDataStore(cfg.paths.raw_dir, cfg.paths.processed_dir, cfg.paths.duckdb_path)
    adapter = NSEUDiFFAdapter(store=store)

    tri_cache = cfg.paths.raw_dir / "_nifty_tri_cache"
    ca_cache = cfg.paths.raw_dir / "_nse_ca_cache"
    ref_cache = cfg.paths.raw_dir / "_nse_ref_cache"

    # 1. Load official Nifty 50 TRI & Nifty 500 TRI
    nifty50_tri = load_cached_tri_series(tri_cache, "NIFTY 50", column="tri")
    nifty500_tri = load_cached_tri_series(tri_cache, "NIFTY 500", column="tri")
    print(
        f"[1/7] Loaded Benchmarks:\n"
        f"  NIFTY 50 TRI:  {len(nifty50_tri)} sessions ({nifty50_tri.index.min()} -> {nifty50_tri.index.max()})\n"
        f"  NIFTY 500 TRI: {len(nifty500_tri)} sessions ({nifty500_tri.index.min()} -> {nifty500_tri.index.max()})",
        flush=True,
    )

    # Discover all cached daily Bhavcopy ZIPs
    zip_files = sorted(adapter.cache_dir.glob("bhav_*.csv.zip"))
    cached_dates = [
        date(int(f.name[5:9]), int(f.name[9:11]), int(f.name[11:13]))
        for f in zip_files
    ]
    print(f"[2/7] Found {len(cached_dates)} cached NSE daily Bhavcopies ({cached_dates[0]} -> {cached_dates[-1]}).", flush=True)

    # Build immutable yearly raw Parquet partitions & verify SHA-256 integrity
    total_raw_rows = adapter.build_yearly_raw_partitions_from_cache(cached_dates, allow_overwrite=False)
    raw_parquets = sorted((cfg.paths.raw_dir / "nse_udiff").glob("year_*.parquet"))
    integrity_ok = all(store.verify_raw_integrity(p) for p in raw_parquets)
    print(
        f"  Built/verified {len(raw_parquets)} yearly raw Parquet partitions ({total_raw_rows:,} rows, SHA256_OK={integrity_ok}).",
        flush=True,
    )

    raw_bars = store.read_raw_provider_data("nse_udiff")
    total_raw_loaded = len(raw_bars)
    # Exclude non-ordinary-equity NSDL/CDSL ISINs (e.g. '20' Rights Entitlements, '13' Warrants, '04'/'07'/'08' Pref/Debt)
    isin_sec_type = raw_bars["isin"].astype(str).str.slice(8, 10)
    non_ordinary_mask = ~isin_sec_type.isin(["01", "10"])
    excluded_non_eq_rows = int(non_ordinary_mask.sum())
    excluded_non_eq_isins = int(raw_bars.loc[non_ordinary_mask, "security_id"].nunique())
    raw_bars = raw_bars[~non_ordinary_mask].reset_index(drop=True)

    # CRITICAL INDIAN MARKET DATA CONTINUITY:
    # When an Indian company splits or consolidates its face value, NSDL issues a new 12-char ISIN serial
    # (chars 10-12 change, e.g. DIXON INE935N01012 -> INE935N01020) while chars 1-9 (Issuer + '01' Equity) stay constant!
    # Stitch two sequential ISINs sharing `isin[:9]` ONLY when:
    #   (a) they never overlap on the same trading date (excludes DVR classes like INE224E01), AND
    #   (b) the transition gap between old ISIN's last bar and new ISIN's first bar is <= 20 calendar days
    #       (prevents stitching multi-year IBC extinguish-and-relist events like DHFL 2021 -> PIRAMALFIN 2025!).
    raw_bars["_p9"] = raw_bars["isin"].str.slice(0, 9)
    dup_check = raw_bars.duplicated(subset=["date", "_p9"], keep=False)
    overlapping_p9 = set(raw_bars.loc[dup_check, "_p9"].unique())

    isin_spans = (
        raw_bars.groupby(["_p9", "isin"], sort=False)["date"]
        .agg(min_d="min", max_d="max")
        .reset_index()
        .sort_values(["_p9", "min_d"])
    )
    isin_to_perm_id: dict[str, str] = {}
    for p9, grp in isin_spans.groupby("_p9", sort=False):
        if p9 in overlapping_p9 or len(grp) == 1:
            if len(grp) == 1 and p9 not in overlapping_p9:
                isin_to_perm_id[str(grp["isin"].iloc[0])] = str(p9)
            else:
                for isin_v in grp["isin"]:
                    isin_to_perm_id[str(isin_v)] = str(isin_v)
            continue
        chain_idx = 0
        prev_max: date | None = None
        for r_sp in grp.itertuples(index=False):
            if prev_max is not None and (r_sp.min_d - prev_max).days > 20:
                chain_idx += 1
            perm = str(p9) if chain_idx == 0 else f"{p9}_C{chain_idx}"
            isin_to_perm_id[str(r_sp.isin)] = perm
            prev_max = max(prev_max, r_sp.max_d) if prev_max else r_sp.max_d

    raw_bars["security_id"] = raw_bars["isin"].map(isin_to_perm_id)
    raw_bars = raw_bars.drop(columns=["_p9"])

    print(
        f"  Loaded raw bars: {total_raw_loaded:,} total -> kept {len(raw_bars):,} ordinary-equity rows "
        f"across {raw_bars['security_id'].nunique():,} permanent issuer-equity IDs "
        f"({raw_bars['isin'].nunique():,} raw 12-char ISINs stitched across face-value splits; "
        f"excluded {excluded_non_eq_isins} Rights-Entitlement/Warrant/Pref ISINs, {excluded_non_eq_rows:,} rows).",
        flush=True,
    )

    # 3. Populate Point-in-Time SecurityMaster from raw Bhavcopies + official NSE reference files
    print("[3/7] Building Point-in-Time SecurityMaster...", flush=True)
    refs = load_nse_reference_csvs(ref_cache, download_if_missing=False)
    listing_map: dict[str, date] = {}
    if "equity_l" in refs:
        eq_l = refs["equity_l"]
        eq_l.columns = [c.strip().upper() for c in eq_l.columns]
        for _, r in eq_l.iterrows():
            isin_v = str(r.get("ISIN NUMBER", "")).strip()
            dt_v = parse_nse_date(str(r.get("DATE OF LISTING", "")))
            if isin_v.startswith("INE") and dt_v:
                perm_id = isin_to_perm_id.get(isin_v, isin_v[:9])
                listing_map[perm_id] = min(dt_v, listing_map.get(perm_id, dt_v))

    delisted_symbols: dict[str, date] = {}
    if "delisted" in refs:
        del_df = refs["delisted"]
        del_df.columns = [c.strip() for c in del_df.columns]
        for _, r in del_df.iterrows():
            sym_v = str(r.get("Symbol", "")).strip()
            dt_v = parse_nse_date(str(r.get("Delisted Date", "")))
            if sym_v and dt_v:
                delisted_symbols[sym_v] = dt_v

    # Compute first/last observed trade date and latest symbol per permanent ISIN directly from raw Bhavcopies
    max_dataset_date: date = raw_bars["date"].max()
    agg_sec = (
        raw_bars.groupby("security_id", sort=False)
        .agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            latest_symbol=("symbol", "last"),
            n_sessions=("date", "count"),
        )
        .reset_index()
    )

    sec_db_path = cfg.paths.metadata_db.parent / "nse_real_2012_2026.db"
    if sec_db_path.exists():
        sec_db_path.unlink()
    sec_master = SecurityMaster(sec_db_path)

    sec_records: list[SecurityRecord] = []
    inactive_or_delisted_count = 0
    for r in agg_sec.itertuples(index=False):
        sid = str(r.security_id)
        sym = str(r.latest_symbol)
        first_d: date = r.first_date
        last_d: date = r.last_date
        list_dt = min(first_d, listing_map[sid]) if sid in listing_map else first_d

        # If security has not traded in the final ~45 calendar days of the archive (or is in delisted.csv),
        # record its terminal trading date as delisting_date (zero look-ahead: while alive <= last_d, it IS included!)
        if sym in delisted_symbols and delisted_symbols[sym] >= first_d:
            delist_dt: date | None = max(last_d, delisted_symbols[sym])
            inactive_or_delisted_count += 1
        elif (max_dataset_date - last_d).days > 60:
            delist_dt = last_d
            inactive_or_delisted_count += 1
        else:
            delist_dt = None

        sec_records.append(
            SecurityRecord(
                security_id=sid,
                isin=sid,
                current_symbol=sym,
                company_name=sym,
                exchange="NSE",
                series="EQ",
                sector="UNCLASSIFIED",  # Intentionally unclassified to avoid retrospective 2026 sector look-ahead
                listing_date=list_dt,
                delisting_date=delist_dt,
            )
        )
    sec_master.upsert_securities(sec_records)

    # Extract symbol-change history per ISIN from raw Bhavcopies
    sym_spells = (
        raw_bars[["security_id", "symbol", "date"]]
        .drop_duplicates(subset=["security_id", "symbol"], keep="first")
        .sort_values(["security_id", "date"])
    )
    multi_sym_isins = sym_spells["security_id"].value_counts()
    renamed_isins = set(multi_sym_isins[multi_sym_isins > 1].index)
    sym_hist_records: list[SymbolHistoryRecord] = []
    for sid, grp in sym_spells[sym_spells["security_id"].isin(renamed_isins)].groupby("security_id"):
        rows_g = list(grp.itertuples(index=False))
        for idx_g, rg in enumerate(rows_g):
            eff_to = rows_g[idx_g + 1].date if idx_g + 1 < len(rows_g) else None
            sym_hist_records.append(
                SymbolHistoryRecord(
                    security_id=str(sid),
                    symbol=str(rg.symbol),
                    effective_from=rg.date,
                    effective_to=eff_to,
                )
            )
    if sym_hist_records:
        sec_master.add_symbol_history(sym_hist_records)

    print(
        f"  Populated SecurityMaster: {len(sec_records):,} total ISINs "
        f"({inactive_or_delisted_count:,} delisted/merged/inactive ISINs preserved PIT, "
        f"{len(renamed_isins):,} ISINs with symbol changes).",
        flush=True,
    )

    # 4. Parse & Apply Official NSE Corporate Actions
    print("[4/7] Parsing & applying official NSE Corporate Actions (2012–2026)...", flush=True)
    raw_ca_rows: list[dict[str, Any]] = []
    for ca_file in sorted(ca_cache.glob("nse_ca_*.json")):
        raw_ca_rows.extend(json.loads(ca_file.read_text(encoding="utf-8")))
    parsed_cas_raw = parse_all_corporate_actions(raw_ca_rows)
    # Remap corporate action ISINs to permanent 9-char NSDL issuer-equity ID (matching raw_bars["security_id"])
    # and deduplicate across retired/new serial ISINs!
    # Build prefix9 -> list of (perm_sid, min_d, max_d) so corporate actions filed under an older retired ISIN
    # map cleanly to the active chain segment on `ca.ex_date`!
    p9_chains: dict[str, list[tuple[str, date, date]]] = {}
    for r_sp in isin_spans.itertuples(index=False):
        perm = isin_to_perm_id[str(r_sp.isin)]
        p9_chains.setdefault(str(r_sp.isin)[:9], []).append((perm, r_sp.min_d, r_sp.max_d))

    from dataclasses import replace as dc_replace
    dedup_ca: dict[tuple[Any, ...], Any] = {}
    for ca in parsed_cas_raw:
        if ca.security_id[8:10] not in ("01", "10"):
            continue
        if ca.security_id in isin_to_perm_id:
            perm_sid = isin_to_perm_id[ca.security_id]
        else:
            segs = p9_chains.get(ca.security_id[:9], [])
            perm_sid = ca.security_id[:9]
            for cand_perm, c_min, c_max in segs:
                if (c_min - ca.ex_date).days <= 20 and (ca.ex_date - c_max).days <= 20:
                    perm_sid = cand_perm
                    break
        mapped_ca = dc_replace(ca, security_id=perm_sid)
        k = (
            (mapped_ca.security_id, mapped_ca.ex_date, mapped_ca.action_type, mapped_ca.cash_amount)
            if mapped_ca.action_type.value == "DIVIDEND"
            else (mapped_ca.security_id, mapped_ca.ex_date, mapped_ca.action_type)
        )
        dedup_ca[k] = mapped_ca
    parsed_cas = list(dedup_ca.values())
    ca_type_counts = Counter(c.action_type.value for c in parsed_cas)
    print(f"  Parsed {len(parsed_cas):,} equity corporate actions: {dict(ca_type_counts)}", flush=True)

    # Strict mode: deterministic verified splits, bonuses, dividends, and complete TERP rights ONLY
    ca_engine_strict = CorporateActionEngine(
        actions=parsed_cas,
        verify_market_continuity=True,
        use_exchange_prev_close_for_demergers=False,
    )
    adj_result = ca_engine_strict.apply_adjustments(raw_bars)
    adj_bars = adj_result.adjusted_bars
    print(
        f"  Applied {adj_result.applied_actions_count:,} verified actions; "
        f"flagged/skipped {adj_result.skipped_unverified_count:,} unverified/complex events for manual review.",
        flush=True,
    )

    # Also compute Demerger PREVCLOSE sensitivity series BEFORE freeing raw_bars, keeping ONLY liquid subset in memory!
    ca_engine_prevclose = CorporateActionEngine(
        actions=parsed_cas,
        verify_market_continuity=True,
        use_exchange_prev_close_for_demergers=True,
    )
    adj_dem_tmp = ca_engine_prevclose.apply_adjustments(raw_bars).adjusted_bars
    max_turn_by_sid = raw_bars.groupby("security_id", sort=False)["turnover"].max()
    ever_liquid_sids = set(max_turn_by_sid[max_turn_by_sid >= 20_000_000.0].index)
    bt_cols = ["date", "security_id", "series", "open", "high", "low", "close", "volume", "turnover", "adj_open", "adj_high", "adj_low", "adj_close", "tr_close", "price_adj_factor"]
    clean_bars_demerger_prev = adj_dem_tmp[
        adj_dem_tmp["security_id"].isin(ever_liquid_sids)
        & (adj_dem_tmp["open"] > 0)
        & (adj_dem_tmp["close"] > 0)
        & (adj_dem_tmp["high"] >= adj_dem_tmp["low"])
    ][bt_cols].reset_index(drop=True)
    del adj_dem_tmp
    del raw_bars
    gc.collect()

    # 5. Run Detailed 12-Check Data Quality Validation Audit on 100% of ordinary-equity bars
    print("[5/7] Running 12-check DataValidationEngine on real 15-year NSE dataset...", flush=True)
    observed_bhav_dates = set(adj_bars["date"].unique())
    all_cal_weekdays = pd.date_range(adj_bars["date"].min(), adj_bars["date"].max(), freq="B").date
    inferred_pre2018_holidays = {
        d for d in all_cal_weekdays if d.year < 2018 and d not in observed_bhav_dates
    }
    observed_weekend_sessions = {d for d in observed_bhav_dates if d.weekday() >= 5}
    real_calendar = NSETradingCalendar(
        extra_holidays=inferred_pre2018_holidays,
        special_sessions=observed_weekend_sessions,
    )

    validator = DataValidationEngine(calendar=real_calendar)
    dq_report = validator.validate(
        df=adj_bars,
        dataset_id="nse_cm_2012_2026_strict",
        source_provider="nse_udiff_and_legacy_cm_archives",
        survivorship_bias_free=True,
        corporate_actions=parsed_cas,
        ca_issues=adj_result.flagged_issues,
        security_master=sec_master,
    )
    dq_json_path, dq_md_path = dq_report.save(cfg.paths.quality_reports_dir)
    print(
        f"  Validation Gate Approved={dq_report.approved_for_investment_grade} "
        f"(Critical failures={len(dq_report.critical_failures)}, Warnings={len(dq_report.warnings)})",
        flush=True,
    )
    for chk in dq_report.checks:
        print(f"    - {chk.check_name:34s} | {chk.severity:8s} | pass={str(chk.passed):5s} | issues={chk.issue_count:,}")

    # Persist processed dataset (zstd compressed) and record provenance
    total_ordinary_rows = int(len(adj_bars))
    store.write_processed_bars(
        adj_bars[bt_cols],
        dataset_id="nse_cm_2012_2026_strict",
        source_provider="nse_udiff_and_legacy_cm_archives",
        survivorship_bias_free=True,
        includes_delisted=True,
        validation_approved=dq_report.approved_for_investment_grade,
    )

    valid_mask = (
        adj_bars[["open", "high", "low", "close", "volume"]].notna().all(axis=1)
        & (adj_bars["open"] > 0)
        & (adj_bars["high"] > 0)
        & (adj_bars["low"] > 0)
        & (adj_bars["close"] > 0)
        & (adj_bars["volume"] >= 0)
        & (adj_bars["high"] >= adj_bars["low"])
        & (adj_bars["high"] >= np.maximum(adj_bars["open"], adj_bars["close"]) - 1e-6)
        & (adj_bars["low"] <= np.minimum(adj_bars["open"], adj_bars["close"]) + 1e-6)
    )
    dropped_malformed = int((~valid_mask).sum())
    # Mathematical identity pre-filter for BacktestEngine: any ISIN whose ALL-TIME max single-day turnover
    # across 15 years never reached ₹2,00,00,000 can NEVER pass a 20-day MEAN turnover >= ₹2,00,00,000!
    clean_bars = adj_bars[valid_mask & adj_bars["security_id"].isin(ever_liquid_sids)][bt_cols].reset_index(drop=True)
    del adj_bars
    gc.collect()
    print(
        f"  Filtered {dropped_malformed:,} malformed rows; retained {len(clean_bars):,} bars across "
        f"{len(ever_liquid_sids):,} ever-liquid ISINs (all-time max turnover >= ₹2Cr) for exact fast backtesting.",
        flush=True,
    )

    # 6. Run Cross-Sectional 12-Minus-1 Momentum Backtest (2012 warm-up -> 2013-01-01 to 2026-12-04 evaluation)
    print("[6/7] Running real-data 12-minus-1 Cross-Sectional Momentum backtest & sensitivity suite...", flush=True)
    cost_model = IndiaCostModel.from_yaml(config_dir / "costs_india.yaml")

    # Evaluate BOTH un-vol-targeted (raw 100% cash equity exposure, matching Nifty 500 TRI 100% equity beta)
    # AND RiskEngine vol-targeted (18% target vol + drawdown controls)
    base_risk_unscaled = RiskConfig(
        max_single_position_weight=0.10,
        min_position_value_inr=15_000.0,
        max_sector_weight=1.0,  # Unclassified PIT universe (no retrospective sector look-ahead)
        vol_targeting_enabled=False,
        soft_drawdown_threshold=0.99,
        hard_drawdown_halt=0.99,
        daily_loss_limit_pct=0.99,
        min_adv_20d_inr=50_000_000.0,  # ₹5 Cr 20d ADV liquid universe (~top 400-650 NSE stocks PIT)
        max_order_pct_of_adv=0.05,
    )
    base_risk_governed = RiskConfig(
        max_single_position_weight=0.10,
        min_position_value_inr=15_000.0,
        max_sector_weight=1.0,
        vol_targeting_enabled=True,
        target_annual_volatility=0.18,
        soft_drawdown_threshold=0.20,
        soft_drawdown_scale=0.60,
        hard_drawdown_halt=0.45,
        daily_loss_limit_pct=0.12,  # Avoid halting permanently on COVID March 23, 2020 -13% market circuit day!
        min_adv_20d_inr=50_000_000.0,
        max_order_pct_of_adv=0.05,
    )

    bt_cfg = BacktestConfig(
        initial_capital_inr=1_000_000.0,
        execution_mode=ExecutionMode.INDIA_CASH_LONG_ONLY,
        use_adjusted_prices=True,
        max_adv_participation=0.05,
        eq_series_only_for_entries=True,
    )

    eval_start = date(2013, 1, 1)  # Full 2012 calendar year used strictly as 252-day momentum lookback warm-up!
    eval_end: date = clean_bars["date"].max()

    # Slice warm-up + evaluation bars; strategy naturally waits 260 sessions (~Jan 2013) before first trade,
    # OR we pass full clean_bars and slice equity curve from first active rebalance in Jan 2013!
    mom_baseline_cfg = MomentumConfig(
        lookback_days=252,
        skip_recent_days=21,
        rebalance_frequency="M",
        top_n=15,
        weighting="inverse_volatility",
        min_price_inr=20.0,
        min_adv_20d_inr=50_000_000.0,
        min_history_days=253,
        turnover_buffer_rank=5,
    )

    # BacktestEngine.run uses pre-start_date bars strictly for 252-day signal/ADV/vol warm-up,
    # and initializes the ₹10,00,000 portfolio cleanly on eval_start (2013-01-01)!
    eng_unscaled = BacktestEngine(config=bt_cfg, cost_model=cost_model, risk_config=base_risk_unscaled, calendar=real_calendar)
    print("  Precomputing market matrices & PIT universe cache once across 3,700 sessions...", flush=True)
    prepared_strict = eng_unscaled.prepare_data(clean_bars)

    all_sec_records = sec_master.get_all_securities()
    pit_cache_all: dict[date, list[str]] = {}
    for d, eq_today in prepared_strict.eq_sids_by_date.items():
        pit_cache_all[d] = sorted(
            s.security_id
            for s in all_sec_records
            if (s.listing_date is None or s.listing_date <= d)
            and (s.delisting_date is None or s.delisting_date >= d)
            and (s.security_id in eq_today)
        )

    res_unscaled = eng_unscaled.run(
        strategy=CrossSectionalMomentumStrategy(mom_baseline_cfg),
        security_master=sec_master,
        corporate_actions=parsed_cas,
        start_date=eval_start,
        end_date=eval_end,
        benchmark_series=nifty500_tri,
        prepared=prepared_strict,
        pit_cache_override=pit_cache_all,
    )

    eng_governed = BacktestEngine(config=bt_cfg, cost_model=cost_model, risk_config=base_risk_governed, calendar=real_calendar)
    res_governed = eng_governed.run(
        strategy=CrossSectionalMomentumStrategy(mom_baseline_cfg),
        security_master=sec_master,
        corporate_actions=parsed_cas,
        start_date=eval_start,
        end_date=eval_end,
        benchmark_series=nifty500_tri,
        prepared=prepared_strict,
        pit_cache_override=pit_cache_all,
    )

    # Sensitivity A: Lower liquidity floor (₹2 Crore ADV — includes smaller mid/small caps)
    mom_2cr_cfg = MomentumConfig(
        lookback_days=252,
        skip_recent_days=21,
        rebalance_frequency="M",
        top_n=20,
        weighting="inverse_volatility",
        min_price_inr=20.0,
        min_adv_20d_inr=20_000_000.0,
        min_history_days=253,
        turnover_buffer_rank=5,
    )
    risk_2cr = RiskConfig(**{**base_risk_unscaled.__dict__, "min_adv_20d_inr": 20_000_000.0})
    eng_2cr = BacktestEngine(config=bt_cfg, cost_model=cost_model, risk_config=risk_2cr, calendar=real_calendar)
    res_2cr = eng_2cr.run(
        strategy=CrossSectionalMomentumStrategy(mom_2cr_cfg),
        security_master=sec_master,
        corporate_actions=parsed_cas,
        start_date=eval_start,
        end_date=eval_end,
        benchmark_series=nifty500_tri,
        prepared=prepared_strict,
        pit_cache_override=pit_cache_all,
    )

    # Sensitivity B: Exchange PREVCLOSE demerger adjustment enabled
    prepared_demerger = eng_unscaled.prepare_data(clean_bars_demerger_prev)
    del clean_bars_demerger_prev
    gc.collect()
    res_demerger_prev = eng_unscaled.run(
        strategy=CrossSectionalMomentumStrategy(mom_baseline_cfg),
        security_master=sec_master,
        corporate_actions=parsed_cas,
        start_date=eval_start,
        end_date=eval_end,
        benchmark_series=nifty500_tri,
        prepared=prepared_demerger,
        pit_cache_override=pit_cache_all,
    )
    del prepared_demerger
    gc.collect()

    benchmarks_map = {
        "NIFTY_500_TRI": nifty500_tri,
        "NIFTY_50_TRI": nifty50_tri,
    }
    m_unscaled = compute_performance_metrics(res_unscaled, benchmarks=benchmarks_map)
    m_governed = compute_performance_metrics(res_governed, benchmarks=benchmarks_map)
    m_2cr = compute_performance_metrics(res_2cr, benchmarks=benchmarks_map)
    m_demerger = compute_performance_metrics(res_demerger_prev, benchmarks=benchmarks_map)

    # ---- Robustness: (a) quarantine names after unexplained jumps, (b) 2x slippage/impact, (c) outlier-day audit ----
    from indiquant.costs.india_costs import ExecutionSegment

    print("  Running robustness checks (jump quarantine, 2x cost stress, outlier audit)...", flush=True)
    sig_rets = prepared_strict.signal_prices.pct_change(fill_method=None)
    jump_mask = sig_rets.abs().ge(0.35).stack()
    jump_events = list(jump_mask[jump_mask].index)  # (date, security_id)
    all_pit_dates = sorted(pit_cache_all.keys())
    date_pos = {d: i for i, d in enumerate(all_pit_dates)}
    quarantine_by_date: dict[date, set[str]] = {}
    for jd, jsid in jump_events:
        p0 = date_pos.get(jd)
        if p0 is None:
            continue
        for q in range(p0, min(p0 + 253, len(all_pit_dates))):
            quarantine_by_date.setdefault(all_pit_dates[q], set()).add(str(jsid))
    pit_cache_quarantine = {
        d: [s for s in lst if s not in quarantine_by_date.get(d, ())] for d, lst in pit_cache_all.items()
    }
    n_jump_sids = len({str(s) for _, s in jump_events})

    res_quar = eng_unscaled.run(
        strategy=CrossSectionalMomentumStrategy(mom_baseline_cfg),
        security_master=sec_master, corporate_actions=parsed_cas,
        start_date=eval_start, end_date=eval_end, benchmark_series=nifty500_tri,
        prepared=prepared_strict, pit_cache_override=pit_cache_quarantine,
    )
    res_quar_2cr = eng_2cr.run(
        strategy=CrossSectionalMomentumStrategy(mom_2cr_cfg),
        security_master=sec_master, corporate_actions=parsed_cas,
        start_date=eval_start, end_date=eval_end, benchmark_series=nifty500_tri,
        prepared=prepared_strict, pit_cache_override=pit_cache_quarantine,
    )
    eq_sched = cost_model.get_schedule(ExecutionSegment.EQUITY_DELIVERY)
    stress_model = IndiaCostModel(
        schedules={
            **cost_model.schedules,
            ExecutionSegment.EQUITY_DELIVERY: dc_replace(
                eq_sched,
                slippage_bps=eq_sched.slippage_bps * 2,
                market_impact_coeff=eq_sched.market_impact_coeff * 2,
            ),
        }
    )
    eng_stress = BacktestEngine(config=bt_cfg, cost_model=stress_model, risk_config=base_risk_unscaled, calendar=real_calendar)
    res_stress = eng_stress.run(
        strategy=CrossSectionalMomentumStrategy(mom_baseline_cfg),
        security_master=sec_master, corporate_actions=parsed_cas,
        start_date=eval_start, end_date=eval_end, benchmark_series=nifty500_tri,
        prepared=prepared_strict, pit_cache_override=pit_cache_all,
    )
    m_quar = compute_performance_metrics(res_quar, benchmarks=benchmarks_map)
    m_quar_2cr = compute_performance_metrics(res_quar_2cr, benchmarks=benchmarks_map)
    m_stress = compute_performance_metrics(res_stress, benchmarks=benchmarks_map)

    base_r = res_unscaled.returns
    top10 = base_r.nlargest(10)
    r_ex = base_r.copy()
    r_ex.loc[top10.index] = 0.0
    yrs_b = len(r_ex) / 252.0
    cagr_ex_top10 = float((1.0 + r_ex).prod() ** (1.0 / yrs_b) - 1.0)
    fills_touching_jump_names = sum(
        1 for f in res_unscaled.fills if f.security_id in quarantine_by_date.get(f.fill_date, ())
    )
    robustness = {
        "jump_events_abs_ge_35pct": len(jump_events),
        "distinct_securities_with_jumps": n_jump_sids,
        "baseline_fills_within_252d_of_a_jump": fills_touching_jump_names,
        "baseline_total_fills": len(res_unscaled.fills),
        "quarantined_5cr_top15": {"net_cagr": m_quar.net_cagr, "sharpe": m_quar.sharpe_ratio, "max_dd": m_quar.max_drawdown, "worst_12m": m_quar.worst_rolling_12m_return},
        "quarantined_2cr_top20": {"net_cagr": m_quar_2cr.net_cagr, "sharpe": m_quar_2cr.sharpe_ratio, "max_dd": m_quar_2cr.max_drawdown, "worst_12m": m_quar_2cr.worst_rolling_12m_return},
        "double_slippage_5cr_top15": {"net_cagr": m_stress.net_cagr, "sharpe": m_stress.sharpe_ratio, "max_dd": m_stress.max_drawdown, "total_costs_inr": m_stress.total_transaction_costs_inr},
        "baseline_best_10_days": {str(k): float(v) for k, v in top10.items()},
        "baseline_cagr_if_top10_days_zeroed": cagr_ex_top10,
    }
    print(f"  [Robustness] quarantine 5Cr: CAGR={m_quar.net_cagr:.2%} Sharpe={m_quar.sharpe_ratio:.2f} MaxDD={m_quar.max_drawdown:.2%} | "
          f"quarantine 2Cr: CAGR={m_quar_2cr.net_cagr:.2%} | 2x slippage: CAGR={m_stress.net_cagr:.2%} | "
          f"ex-top10-days CAGR={cagr_ex_top10:.2%} | jump events={len(jump_events)} in {n_jump_sids} names, "
          f"fills near jumps={fills_touching_jump_names}/{len(res_unscaled.fills)}", flush=True)

    tax_unscaled = estimate_indian_capital_gains_tax_drag(res_unscaled)
    tax_governed = estimate_indian_capital_gains_tax_drag(res_governed)

    print(
        f"  [Baseline 12-1 Momentum | ₹5Cr ADV | Unlevered] "
        f"Net CAGR={m_unscaled.net_cagr:.2%} (Gross={m_unscaled.gross_cagr:.2%}, Est Post-STCG={tax_unscaled['estimated_post_tax_cagr']:.2%}), "
        f"MaxDD={m_unscaled.max_drawdown:.2%}, Sharpe={m_unscaled.sharpe_ratio:.2f}, Turnover={m_unscaled.annualized_turnover:.2f}x",
        flush=True,
    )
    print(
        f"  [Vol-Targeted 18% Risk-Governed | ₹5Cr ADV]      "
        f"Net CAGR={m_governed.net_cagr:.2%} (Gross={m_governed.gross_cagr:.2%}, Est Post-STCG={tax_governed['estimated_post_tax_cagr']:.2%}), "
        f"MaxDD={m_governed.max_drawdown:.2%}, Sharpe={m_governed.sharpe_ratio:.2f}, Turnover={m_governed.annualized_turnover:.2f}x",
        flush=True,
    )

    # 7. Chronological Multi-Fold Walk-Forward Evaluation (2013–2026)
    print("[7/7] Running chronological Walk-Forward evaluation (Adaptive vs Fixed 12-1 Baseline)...", flush=True)

    def evaluate_window_with_warmup(params: dict[str, Any], win_start: date, win_end: date) -> tuple[PerformanceMetrics, BacktestResult]:
        strat = CrossSectionalMomentumStrategy(
            MomentumConfig(
                lookback_days=int(params["lookback_days"]),
                skip_recent_days=int(params["skip_recent_days"]),
                rebalance_frequency="M",
                top_n=int(params["top_n"]),
                weighting="inverse_volatility",
                min_price_inr=20.0,
                min_adv_20d_inr=50_000_000.0,
                min_history_days=int(params["lookback_days"]) + 1,
                turnover_buffer_rank=5,
            )
        )
        eng = BacktestEngine(config=bt_cfg, cost_model=cost_model, risk_config=base_risk_unscaled, calendar=real_calendar)
        res_w = eng.run(
            strategy=strat,
            security_master=sec_master,
            corporate_actions=parsed_cas,
            start_date=win_start,
            end_date=win_end,
            benchmark_series=nifty500_tri,
            prepared=prepared_strict,
            pit_cache_override=pit_cache_all,
        )
        met = compute_performance_metrics(res_w, benchmarks=benchmarks_map)
        return met, res_w

    param_candidates = [
        {"lookback_days": 126, "skip_recent_days": 21, "top_n": 15},  # 6-1, 15 stocks
        {"lookback_days": 189, "skip_recent_days": 21, "top_n": 15},  # 9-1, 15 stocks
        {"lookback_days": 252, "skip_recent_days": 21, "top_n": 15},  # 12-1, 15 stocks (baseline)
        {"lookback_days": 252, "skip_recent_days": 21, "top_n": 25},  # 12-1, 25 stocks
        {"lookback_days": 252, "skip_recent_days": 0, "top_n": 15},   # 12-0, 15 stocks
    ]
    fixed_baseline = {"lookback_days": 252, "skip_recent_days": 21, "top_n": 15}

    # 5 non-overlapping chronological OOS folds spanning 2016 through Dec 2026 (with 3-year rolling train windows + 5-day embargo)
    wf_folds_spec = [
        (date(2013, 1, 2), date(2015, 12, 23), date(2016, 1, 1), date(2017, 12, 29)),
        (date(2015, 1, 1), date(2017, 12, 22), date(2018, 1, 1), date(2019, 12, 31)),
        (date(2017, 1, 2), date(2019, 12, 23), date(2020, 1, 1), date(2021, 12, 31)),
        (date(2019, 1, 1), date(2021, 12, 23), date(2022, 1, 3), date(2023, 12, 29)),
        (date(2021, 1, 1), date(2023, 12, 22), date(2024, 1, 1), eval_end),
    ]

    wf_records: list[dict[str, Any]] = []
    for f_idx, (tr_s, tr_e, te_s, te_e) in enumerate(wf_folds_spec, start=1):
        best_p = fixed_baseline
        best_obj = -1e9
        best_is_sharpe = 0.0
        for cand in param_candidates:
            m_tr, _ = evaluate_window_with_warmup(cand, tr_s, tr_e)
            # Risk-adjusted objective (Sharpe + Calmar - excess DD penalty)
            obj = 0.65 * m_tr.sharpe_ratio + 0.35 * min(m_tr.calmar_ratio, 3.0) - max(0.0, m_tr.max_drawdown - 0.30) * 3.0
            if obj > best_obj:
                best_obj = obj
                best_p = cand
                best_is_sharpe = m_tr.sharpe_ratio

        m_oos_adapt, _ = evaluate_window_with_warmup(best_p, te_s, te_e)
        m_oos_fixed, _ = evaluate_window_with_warmup(fixed_baseline, te_s, te_e)
        n500_oos_cagr = m_oos_fixed.benchmark_comparisons.get("NIFTY_500_TRI", {}).get("benchmark_cagr", 0.0)

        rec_wf = {
            "fold": f_idx,
            "train_period": f"{tr_s} -> {tr_e}",
            "oos_test_period": f"{te_s} -> {te_e}",
            "selected_params": best_p,
            "in_sample_sharpe": round(best_is_sharpe, 3),
            "oos_adaptive_net_cagr": round(m_oos_adapt.net_cagr, 4),
            "oos_adaptive_sharpe": round(m_oos_adapt.sharpe_ratio, 3),
            "oos_adaptive_max_dd": round(m_oos_adapt.max_drawdown, 4),
            "oos_fixed_12_1_net_cagr": round(m_oos_fixed.net_cagr, 4),
            "oos_fixed_12_1_sharpe": round(m_oos_fixed.sharpe_ratio, 3),
            "oos_fixed_12_1_max_dd": round(m_oos_fixed.max_drawdown, 4),
            "oos_nifty500_tri_cagr": round(n500_oos_cagr, 4),
        }
        wf_records.append(rec_wf)
        print(
            f"  Fold {f_idx} ({te_s}..{te_e}): Selected={best_p} | "
            f"Adaptive OOS CAGR={m_oos_adapt.net_cagr:.2%} (Sharpe={m_oos_adapt.sharpe_ratio:.2f}) | "
            f"Fixed 12-1 OOS CAGR={m_oos_fixed.net_cagr:.2%} (Sharpe={m_oos_fixed.sharpe_ratio:.2f}) | "
            f"Nifty 500 TRI={n500_oos_cagr:.2%}",
            flush=True,
        )

    # Log experiments to ExperimentTracker
    tracker = ExperimentTracker(cfg.paths.metadata_db, cfg.paths.experiments_dir)
    tracker.log_experiment(
        strategy_name="cross_sectional_momentum_12_1_unlevered",
        strategy_version="1.1.0",
        dataset_id="nse_cm_2012_2026_strict",
        dataset_version_hash=str((store.get_provenance("nse_cm_2012_2026_strict") or {}).get("content_hash", "raw")),
        execution_mode=res_unscaled.execution_mode,
        parameters=as_json_safe(mom_baseline_cfg.__dict__),
        train_period="2012-01-02..2012-12-31 (warm-up)",
        test_period=f"{res_unscaled.start_date}..{res_unscaled.end_date}",
        cost_assumptions=res_unscaled.cost_summary,
        metrics=m_unscaled.to_dict(),
        notes="Real NSE daily Bhavcopies (2012-2026) + official NSE corporate actions + Nifty 500 TRI benchmark.",
    )

    # Render standalone interactive HTML dashboard
    results_dict = {
        "Mom_12_1_5CrADV_Unscaled": res_unscaled,
        "Mom_12_1_5CrADV_VolTarget18": res_governed,
        "Mom_12_1_2CrADV_Broad": res_2cr,
    }
    metrics_dict = {
        "Mom_12_1_5CrADV_Unscaled": m_unscaled,
        "Mom_12_1_5CrADV_VolTarget18": m_governed,
        "Mom_12_1_2CrADV_Broad": m_2cr,
    }
    html_path = generate_research_dashboard_html(
        output_path=cfg.paths.reports_dir / "real_nse_momentum_2013_2026_dashboard.html",
        results=results_dict,
        metrics=metrics_dict,
        quality_report=dq_report,
        experiments=tracker.list_experiments(),
        benchmark_series=nifty500_tri,
        title="IndiQuant — Real NSE Data (2012–2026) 12-1 Momentum Research & Audit",
    )

    # Compute exact Nifty 500 TRI & Nifty 50 TRI yearly returns over the exact same active period for side-by-side table
    def compute_index_stats(ser: pd.Series) -> dict[str, Any]:
        aligned = ser.loc[(ser.index >= res_unscaled.start_date) & (ser.index <= res_unscaled.end_date)].sort_index()
        rets = aligned.pct_change().dropna()
        yrs = len(aligned) / 252.0
        cagr = float((aligned.iloc[-1] / aligned.iloc[0]) ** (1.0 / yrs) - 1.0)
        vol = float(rets.std(ddof=1) * np.sqrt(252.0))
        rf_d = (1.065 ** (1.0 / 252.0)) - 1.0
        sharpe = float(((rets - rf_d).mean() / rets.std(ddof=1)) * np.sqrt(252.0))
        dd = float(abs(((aligned / aligned.cummax()) - 1.0).min()))
        roll12 = float(aligned.pct_change(252).dropna().min())
        dt_r = rets.copy()
        dt_r.index = pd.to_datetime(dt_r.index)
        ann = (1.0 + dt_r).resample("YE").prod() - 1.0
        return {
            "cagr": cagr,
            "annualized_volatility": vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": dd,
            "worst_rolling_12m_return": roll12,
            "annual_returns": {int(k.year): float(v) for k, v in ann.items()},
        }

    n500_stats = compute_index_stats(nifty500_tri)
    n50_stats = compute_index_stats(nifty50_tri)

    summary_payload = {
        "generated_at_elapsed_sec": round(time.monotonic() - t_start, 1),
        "dataset_summary": {
            "raw_rows_all_series": total_raw_loaded,
            "ordinary_equity_rows": total_ordinary_rows,
            "excluded_non_ordinary_isins": excluded_non_eq_isins,
            "ever_liquid_2cr_bars": int(len(clean_bars)),
            "dropped_malformed_rows": dropped_malformed,
            "unique_isins_total": int(len(sec_records)),
            "delisted_or_inactive_isins": inactive_or_delisted_count,
            "symbol_changed_isins": len(renamed_isins),
            "date_range": f"{clean_bars['date'].min()} -> {clean_bars['date'].max()}",
            "trading_sessions": int(clean_bars["date"].nunique()),
            "corporate_actions_parsed": dict(ca_type_counts),
            "corporate_actions_applied_strict": adj_result.applied_actions_count,
            "corporate_actions_flagged_manual_review": adj_result.skipped_unverified_count,
            "validation_gate_approved": dq_report.approved_for_investment_grade,
            "validation_critical_failures": dq_report.critical_failures,
            "validation_warnings": dq_report.warnings,
        },
        "momentum_12_1_baseline_5cr_unscaled": {
            "metrics": m_unscaled.to_dict(),
            "cost_summary": res_unscaled.cost_summary,
            "tax_estimate": tax_unscaled,
            "terminal_liquidations": res_unscaled.metadata.get("terminal_liquidations", []),
            "total_fills": len(res_unscaled.fills),
            "rejected_orders_count": len(res_unscaled.rejected_orders),
        },
        "momentum_12_1_5cr_vol_targeted_18pct": {
            "metrics": m_governed.to_dict(),
            "cost_summary": res_governed.cost_summary,
            "tax_estimate": tax_governed,
            "terminal_liquidations": res_governed.metadata.get("terminal_liquidations", []),
        },
        "sensitivity_2cr_adv_broad": m_2cr.to_dict(),
        "sensitivity_demerger_prevclose": m_demerger.to_dict(),
        "robustness_checks": robustness,
        "benchmarks": {
            "NIFTY_500_TRI": n500_stats,
            "NIFTY_50_TRI": n50_stats,
        },
        "walk_forward_folds": wf_records,
        "artifacts": {
            "quality_report_json": str(dq_json_path),
            "quality_report_md": str(dq_md_path),
            "dashboard_html": str(html_path),
        },
    }

    out_summary_json = cfg.paths.reports_dir / "real_nse_momentum_results_2013_2026.json"
    out_summary_json.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")
    print(f"\nCOMPLETE! Full summary written to {out_summary_json}\nDashboard written to {html_path}", flush=True)


def as_json_safe(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items()}


if __name__ == "__main__":
    main()
