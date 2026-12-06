"""Research Script 01: Historical Data Ingestion, Corporate Action Processing & Quality Audit.

Run after downloading NSE UDiFF bhavcopies (`indiquant ingest-nse --start 2024-07-08 --end 2024-12-31`)
or importing licensed vendor exports (CMIE ProwessDx / DotEx) into `data/raw/vendor_imports/`.
"""

from __future__ import annotations

from indiquant.config import load_platform_config
from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.corporate_actions import CorporateActionEngine
from indiquant.data.security_master import SecurityMaster
from indiquant.data.storage import MarketDataStore
from indiquant.data.validation import DataValidationEngine


def run_audit(provider: str = "nse_udiff", dataset_id: str = "nse_eq_validated") -> None:
    cfg = load_platform_config()
    cfg.paths.ensure_directories()

    store = MarketDataStore(cfg.paths.raw_dir, cfg.paths.processed_dir, cfg.paths.duckdb_path)
    raw = store.read_raw_provider_data(provider)
    if raw.empty:
        print(
            f"[BLOCKER] No raw data found for provider '{provider}' under {cfg.paths.raw_dir / provider}.\n"
            "Run `indiquant ingest-nse --start YYYY-MM-DD --end YYYY-MM-DD` or import vendor files first."
        )
        return

    sec_master = SecurityMaster(cfg.paths.metadata_db)
    ca_engine = CorporateActionEngine(actions=[])
    adj_res = ca_engine.apply_adjustments(raw)

    validator = DataValidationEngine(calendar=NSETradingCalendar())
    report = validator.validate(
        df=adj_res.adjusted_bars,
        dataset_id=dataset_id,
        source_provider=provider,
        survivorship_bias_free=(provider != "yahoo_finance"),
        ca_issues=adj_res.flagged_issues,
        security_master=sec_master,
    )
    json_path, md_path = report.save(cfg.paths.quality_reports_dir)
    store.write_processed_bars(
        adj_res.adjusted_bars,
        dataset_id=dataset_id,
        source_provider=provider,
        survivorship_bias_free=(provider != "yahoo_finance"),
        includes_delisted=(provider != "yahoo_finance"),
        validation_approved=report.approved_for_investment_grade,
    )
    print(f"Validation complete. Approved={report.approved_for_investment_grade}")
    print(f"Reports saved to:\n  - {json_path}\n  - {md_path}")


if __name__ == "__main__":
    run_audit()
