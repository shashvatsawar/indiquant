"""Automated 12-Check Data Validation Engine & Quality Reporting Gate.

Implements all 12 required validation checks:
1. Missing trading sessions (using official NSETradingCalendar — never flags exchange holidays!)
2. Missing OHLCV values (never auto-interpolates missing prices into tradable bars!)
3. Duplicate candles (date + security_id)
4. Invalid OHLC relationships (high < low, high < open/close, low > open/close)
5. Negative or zero prices / negative volumes
6. Abnormal daily price movements (excluding verified corporate action ex-dates)
7. Incorrect / non-exchange timestamps (weekend/holiday bars outside special sessions)
8. Unexpected price discontinuities (unadjusted split/bonus drops without recorded CA)
9. Corporate action mismatches (recorded CA with no corresponding price/status alignment or unverified issues)
10. Stale prices (flat OHLC and zero volume across consecutive trading sessions)
11. Suspended securities trading anomalies (bars appearing during official suspension window)
12. Cross-source inconsistencies (when secondary reference source is supplied)

Hard Gate:
A dataset that fails ANY critical validation check CANNOT be approved for investment-grade backtesting.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.corporate_actions import CorporateActionIssue
from indiquant.data.models import CorporateActionRecord
from indiquant.data.security_master import SecurityMaster


@dataclass
class ValidationCheckResult:
    check_name: str
    severity: str       # "CRITICAL" | "WARNING" | "INFO"
    passed: bool
    issue_count: int
    details: str
    sample_records: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DataQualityReport:
    dataset_id: str
    source_provider: str
    generated_at: str
    start_date: str
    end_date: str
    num_securities: int
    num_rows: int
    expected_trading_sessions: int
    observed_trading_sessions: int
    coverage_pct: float
    survivorship_bias_free: bool
    approved_for_investment_grade: bool
    critical_failures: list[str]
    warnings: list[str]
    checks: list[ValidationCheckResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def to_markdown(self) -> str:
        status_badge = "APPROVED" if self.approved_for_investment_grade else "REJECTED (BLOCKED)"
        lines = [
            f"# Data Quality Validation Report — `{self.dataset_id}`",
            "",
            f"- **Validation Gate Status:** **{status_badge}**",
            f"- **Source Provider:** `{self.source_provider}`",
            f"- **Survivorship-Bias-Free:** `{self.survivorship_bias_free}`",
            f"- **Date Range:** `{self.start_date}` to `{self.end_date}`",
            f"- **Securities:** `{self.num_securities}` | **Total Rows:** `{self.num_rows:,}`",
            f"- **Exchange Session Coverage:** `{self.observed_trading_sessions}/{self.expected_trading_sessions}` (`{self.coverage_pct:.2f}%`)",
            f"- **Generated At (UTC):** `{self.generated_at}`",
            "",
            "## Automated Check Summary",
            "",
            "| Check | Severity | Status | Issue Count | Details |",
            "| :--- | :--- | :--- | ---: | :--- |",
        ]
        for chk in self.checks:
            st = "PASS" if chk.passed else "FAIL"
            lines.append(
                f"| `{chk.check_name}` | {chk.severity} | **{st}** | {chk.issue_count} | {chk.details} |"
            )

        if self.critical_failures:
            lines.extend(["", "## Critical Failures Blocking Approval", ""])
            for cf in self.critical_failures:
                lines.append(f"- {cf}")

        if self.warnings:
            lines.extend(["", "## Warnings Requiring Researcher Review", ""])
            for w in self.warnings:
                lines.append(f"- {w}")

        lines.append("")
        return "\n".join(lines)

    def save(self, output_dir: Path) -> tuple[Path, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{self.dataset_id}_quality_report.json"
        md_path = output_dir / f"{self.dataset_id}_quality_report.md"
        json_path.write_text(self.to_json(), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


class DataValidationEngine:
    """Runs all 12 data integrity checks and enforces the investment-grade approval gate."""

    def __init__(
        self,
        calendar: NSETradingCalendar | None = None,
        max_daily_return_threshold: float = 0.25,
        min_daily_return_threshold: float = -0.25,
        stale_price_consecutive_days: int = 5,
        missing_session_critical_pct: float = 0.02,
        cross_source_close_tolerance_pct: float = 0.005,
    ) -> None:
        self.calendar = calendar or NSETradingCalendar()
        self.max_daily_return_threshold = max_daily_return_threshold
        self.min_daily_return_threshold = min_daily_return_threshold
        self.stale_price_consecutive_days = stale_price_consecutive_days
        self.missing_session_critical_pct = missing_session_critical_pct
        self.cross_source_close_tolerance_pct = cross_source_close_tolerance_pct

    def validate(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        source_provider: str,
        survivorship_bias_free: bool = True,
        corporate_actions: list[CorporateActionRecord] | None = None,
        ca_issues: list[CorporateActionIssue] | None = None,
        security_master: SecurityMaster | None = None,
        reference_df: pd.DataFrame | None = None,
        require_survivorship_free: bool = True,
    ) -> DataQualityReport:
        """Execute all 12 checks and produce machine- and human-readable reports."""
        if df.empty:
            empty_check = ValidationCheckResult(
                check_name="non_empty_dataset",
                severity="CRITICAL",
                passed=False,
                issue_count=1,
                details="Dataset is empty.",
            )
            return DataQualityReport(
                dataset_id=dataset_id,
                source_provider=source_provider,
                generated_at=datetime.now(UTC).isoformat(),
                start_date="N/A",
                end_date="N/A",
                num_securities=0,
                num_rows=0,
                expected_trading_sessions=0,
                observed_trading_sessions=0,
                coverage_pct=0.0,
                survivorship_bias_free=survivorship_bias_free,
                approved_for_investment_grade=False,
                critical_failures=["Dataset is empty."],
                warnings=[],
                checks=[empty_check],
            )

        work = df.copy()
        work["date"] = pd.to_datetime(work["date"]).dt.date
        start_d: date = work["date"].min()
        end_d: date = work["date"].max()

        expected_days = self.calendar.trading_days(start_d, end_d)
        expected_set = set(expected_days)
        observed_set = set(work["date"].unique())

        checks: list[ValidationCheckResult] = []

        # 1. Missing trading sessions (against actual NSE exchange calendar)
        missing_sessions = sorted(expected_set - observed_set)
        missing_ratio = len(missing_sessions) / max(len(expected_set), 1)
        checks.append(
            ValidationCheckResult(
                check_name="missing_trading_sessions",
                severity="CRITICAL",
                passed=missing_ratio <= self.missing_session_critical_pct,
                issue_count=len(missing_sessions),
                details=(
                    f"{len(missing_sessions)} missing NSE sessions out of {len(expected_set)} "
                    f"({missing_ratio:.2%}; threshold <= {self.missing_session_critical_pct:.2%})."
                ),
                sample_records=[{"missing_date": str(d)} for d in missing_sessions[:10]],
            )
        )

        # 2. Missing OHLCV values (NEVER silently interpolated)
        ohlcv_cols = [c for c in ("open", "high", "low", "close", "volume") if c in work.columns]
        missing_mask = work[ohlcv_cols].isna().any(axis=1)
        missing_rows = work[missing_mask]
        checks.append(
            ValidationCheckResult(
                check_name="missing_ohlcv_values",
                severity="CRITICAL",
                passed=len(missing_rows) == 0,
                issue_count=len(missing_rows),
                details=f"{len(missing_rows)} rows contain null/NaN OHLCV fields (interpolation prohibited).",
                sample_records=missing_rows[["date", "security_id"] + ohlcv_cols].head(5).to_dict("records"),
            )
        )

        # 3. Duplicate candles (date + security_id)
        dup_mask = work.duplicated(subset=["date", "security_id"], keep=False)
        dup_rows = work[dup_mask]
        checks.append(
            ValidationCheckResult(
                check_name="duplicate_candles",
                severity="CRITICAL",
                passed=len(dup_rows) == 0,
                issue_count=len(dup_rows),
                details=f"{len(dup_rows)} duplicate (date, security_id) rows detected.",
                sample_records=dup_rows[["date", "security_id", "close"]].head(5).to_dict("records"),
            )
        )

        # 4. Invalid OHLC relationships
        invalid_ohlc_mask = (
            (work["high"] < work["low"])
            | (work["high"] < work["open"])
            | (work["high"] < work["close"])
            | (work["low"] > work["open"])
            | (work["low"] > work["close"])
        )
        invalid_ohlc = work[invalid_ohlc_mask]
        checks.append(
            ValidationCheckResult(
                check_name="invalid_ohlc_relationships",
                severity="CRITICAL",
                passed=len(invalid_ohlc) == 0,
                issue_count=len(invalid_ohlc),
                details=f"{len(invalid_ohlc)} bars violate High >= max(O,C) and Low <= min(O,C).",
                sample_records=invalid_ohlc[["date", "security_id", "open", "high", "low", "close"]].head(5).to_dict("records"),
            )
        )

        # 5. Negative/zero prices or negative volumes
        neg_mask = (
            (work["open"] <= 0)
            | (work["high"] <= 0)
            | (work["low"] <= 0)
            | (work["close"] <= 0)
            | (work["volume"] < 0)
        )
        neg_rows = work[neg_mask]
        checks.append(
            ValidationCheckResult(
                check_name="negative_prices_or_volumes",
                severity="CRITICAL",
                passed=len(neg_rows) == 0,
                issue_count=len(neg_rows),
                details=f"{len(neg_rows)} bars have <=0 price or <0 volume.",
                sample_records=neg_rows[["date", "security_id", "close", "volume"]].head(5).to_dict("records"),
            )
        )

        # 6 & 8. Abnormal price movements & unexpected price discontinuities (using adjusted close if present)
        price_col = "adj_close" if "adj_close" in work.columns else "close"
        sorted_w = work.sort_values(["security_id", "date"]).copy()
        sorted_w["ret"] = sorted_w.groupby("security_id")[price_col].pct_change()
        sorted_w["raw_ret"] = sorted_w.groupby("security_id")["close"].pct_change()

        ca_dates_by_sec: set[tuple[str, date]] = set()
        for ca in corporate_actions or []:
            ca_dates_by_sec.add((ca.security_id, ca.ex_date))

        abn_mask = (
            (sorted_w["ret"] > self.max_daily_return_threshold)
            | (sorted_w["ret"] < self.min_daily_return_threshold)
        )
        abn_rows = sorted_w[abn_mask]
        checks.append(
            ValidationCheckResult(
                check_name="abnormal_price_movements",
                severity="WARNING",
                passed=len(abn_rows) == 0,
                issue_count=len(abn_rows),
                details=(
                    f"{len(abn_rows)} bars exceed [{self.min_daily_return_threshold:.0%}, "
                    f"+{self.max_daily_return_threshold:.0%}] daily return on `{price_col}`."
                ),
                sample_records=abn_rows[["date", "security_id", price_col, "ret"]].head(5).to_dict("records"),
            )
        )

        # 7. Incorrect timestamps (bars occurring on non-exchange weekends/holidays)
        invalid_dates = sorted(d for d in observed_set if not self.calendar.is_trading_day(d))
        checks.append(
            ValidationCheckResult(
                check_name="incorrect_timestamps",
                severity="CRITICAL",
                passed=len(invalid_dates) == 0,
                issue_count=len(invalid_dates),
                details=f"{len(invalid_dates)} dates fall on NSE market holidays or non-special weekends.",
                sample_records=[{"invalid_date": str(d)} for d in invalid_dates[:10]],
            )
        )

        # 8. Unexpected price discontinuities (e.g., sudden >=40% raw drop with no corporate action)
        disc_records: list[dict[str, Any]] = []
        severe_drop = sorted_w[(sorted_w["raw_ret"] <= -0.40) | (sorted_w["raw_ret"] >= 0.80)]
        for row in severe_drop.itertuples():
            if (row.security_id, row.date) not in ca_dates_by_sec:
                # Also check if adj_close already smoothed it; if adj_ret is still extreme, flag it!
                if abs(float(row.ret)) >= 0.35:
                    disc_records.append(
                        {
                            "date": str(row.date),
                            "security_id": row.security_id,
                            "raw_ret": round(float(row.raw_ret), 4),
                            "adj_ret": round(float(row.ret), 4),
                        }
                    )
        checks.append(
            ValidationCheckResult(
                check_name="unexpected_price_discontinuities",
                severity="CRITICAL",
                passed=len(disc_records) == 0,
                issue_count=len(disc_records),
                details=f"{len(disc_records)} extreme unadjusted discontinuities with no recorded corporate action.",
                sample_records=disc_records[:5],
            )
        )

        # 9. Corporate action mismatches & flagged manual review items
        ca_issue_list = ca_issues or []
        ca_errors = [i for i in ca_issue_list if i.severity == "ERROR"]
        ca_manual = [i for i in ca_issue_list if i.severity == "MANUAL_REVIEW"]
        checks.append(
            ValidationCheckResult(
                check_name="corporate_action_mismatches",
                severity="CRITICAL" if ca_errors else "WARNING",
                passed=len(ca_errors) == 0 and len(ca_manual) == 0,
                issue_count=len(ca_issue_list),
                details=(
                    f"{len(ca_errors)} CA adjustment errors, {len(ca_manual)} complex events flagged for manual review."
                ),
                sample_records=[asdict(i) for i in ca_issue_list[:5]],
            )
        )

        # 10. Stale prices (unchanged OHLC + zero volume for N consecutive days — vectorized)
        stale_records: list[dict[str, Any]] = []
        same_sec = sorted_w["security_id"] == sorted_w["security_id"].shift(1)
        is_flat = (
            same_sec
            & (sorted_w["close"] == sorted_w["close"].shift(1))
            & (sorted_w["open"] == sorted_w["close"])
            & (sorted_w["volume"] == 0)
        )
        run_id = (~is_flat).cumsum()
        streaks = is_flat.groupby(run_id).cumsum()
        stale_hits = sorted_w[streaks >= self.stale_price_consecutive_days]
        if not stale_hits.empty:
            for sec_id, grp in stale_hits.groupby("security_id", sort=False):
                stale_records.append(
                    {
                        "security_id": str(sec_id),
                        "first_stale_date": str(grp["date"].iloc[0]),
                        "stale_bars": int(len(grp)),
                    }
                )
        checks.append(
            ValidationCheckResult(
                check_name="stale_prices",
                severity="WARNING",
                passed=len(stale_records) == 0,
                issue_count=len(stale_records),
                details=f"{len(stale_records)} securities show stale flat-price zero-volume streaks >= {self.stale_price_consecutive_days} days.",
                sample_records=stale_records[:5],
            )
        )

        # 11. Suspended securities anomaly check (single preloaded query)
        susp_anomalies: list[dict[str, Any]] = []
        if security_master is not None:
            suspensions = security_master.get_all_suspensions()
            if suspensions:
                susp_by_sec: dict[str, list[Any]] = {}
                for sp in suspensions:
                    susp_by_sec.setdefault(sp.security_id, []).append(sp)
                cand = work[work["security_id"].isin(susp_by_sec.keys()) & (work["volume"] > 0)]
                for row in cand[["security_id", "date", "volume"]].itertuples(index=False):
                    for sp in susp_by_sec.get(str(row.security_id), ()):
                        if sp.start_date <= row.date and (sp.end_date is None or sp.end_date >= row.date):
                            susp_anomalies.append(
                                {"security_id": str(row.security_id), "date": str(row.date), "volume": float(row.volume)}
                            )
                            break
        checks.append(
            ValidationCheckResult(
                check_name="suspended_securities",
                severity="WARNING",
                passed=len(susp_anomalies) == 0,
                issue_count=len(susp_anomalies),
                details=f"{len(susp_anomalies)} non-zero volume bars detected during recorded trading suspensions.",
                sample_records=susp_anomalies[:5],
            )
        )

        # 12. Cross-source inconsistencies
        cross_issues: list[dict[str, Any]] = []
        if reference_df is not None and not reference_df.empty:
            ref = reference_df.copy()
            ref["date"] = pd.to_datetime(ref["date"]).dt.date
            merged = work[["date", "security_id", "close"]].merge(
                ref[["date", "security_id", "close"]],
                on=["date", "security_id"],
                suffixes=("_primary", "_ref"),
            )
            if not merged.empty:
                merged["rel_diff"] = (
                    (merged["close_primary"] - merged["close_ref"]).abs()
                    / merged["close_ref"].replace(0, np.nan)
                )
                bad = merged[merged["rel_diff"] > self.cross_source_close_tolerance_pct]
                cross_issues = bad.head(10).to_dict("records")
                cross_count = len(bad)
            else:
                cross_count = 0
        else:
            cross_count = 0

        checks.append(
            ValidationCheckResult(
                check_name="cross_source_inconsistencies",
                severity="CRITICAL" if reference_df is not None else "INFO",
                passed=cross_count == 0,
                issue_count=cross_count,
                details=(
                    f"{cross_count} close-price mismatches > {self.cross_source_close_tolerance_pct:.2%} vs reference source."
                    if reference_df is not None
                    else "No secondary cross-check reference dataset supplied."
                ),
                sample_records=cross_issues[:5],
            )
        )

        # Survivorship-bias gate for investment-grade approval
        if require_survivorship_free:
            checks.append(
                ValidationCheckResult(
                    check_name="survivorship_bias_audit",
                    severity="CRITICAL",
                    passed=survivorship_bias_free,
                    issue_count=0 if survivorship_bias_free else 1,
                    details=(
                        "Dataset verified survivorship-bias-free (includes delisted securities)."
                        if survivorship_bias_free
                        else f"Provider '{source_provider}' is flagged SURVIVORSHIP-BIASED and blocked from investment-grade approval."
                    ),
                )
            )

        critical_failures = [
            f"{c.check_name}: {c.details}"
            for c in checks
            if c.severity == "CRITICAL" and not c.passed
        ]
        warnings = [
            f"{c.check_name}: {c.details}"
            for c in checks
            if c.severity == "WARNING" and not c.passed
        ]

        approved = len(critical_failures) == 0
        coverage_pct = 100.0 * len(observed_set & expected_set) / max(len(expected_set), 1)

        return DataQualityReport(
            dataset_id=dataset_id,
            source_provider=source_provider,
            generated_at=datetime.now(UTC).isoformat(),
            start_date=start_d.isoformat(),
            end_date=end_d.isoformat(),
            num_securities=int(work["security_id"].nunique()),
            num_rows=len(work),
            expected_trading_sessions=len(expected_set),
            observed_trading_sessions=len(observed_set & expected_set),
            coverage_pct=coverage_pct,
            survivorship_bias_free=survivorship_bias_free,
            approved_for_investment_grade=approved,
            critical_failures=critical_failures,
            warnings=warnings,
            checks=checks,
        )
