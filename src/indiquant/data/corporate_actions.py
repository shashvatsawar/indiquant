"""Corporate Actions Engine for Indian Equities.

Supports:
- Stock splits (face-value splits & consolidations)
- Bonus issues
- Cash dividends (separate Total-Return series vs Price-Adjusted series)
- Rights issues (standard TERP adjustment when subscription price & ratio are verified)
- Mergers & Demergers (computes adjustment when verified entitlement or official NSE ex-date PREVCLOSE exists; otherwise flags for manual review)
- Delistings & Symbol changes

Strict invariant:
- Raw OHLCV columns are NEVER mutated or overwritten.
- Never silently invents corporate action adjustments for ambiguous/unverified events.
- Cross-checks parsed ratios against observed raw ex-date market prices when `verify_market_continuity=True`
  so cancelled/duplicate/mis-stated filings cannot create artificial return spikes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from indiquant.data.models import (
    AdjustmentReviewStatus,
    CorporateActionRecord,
    CorporateActionType,
)
from indiquant.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class CorporateActionIssue:
    action_id: str
    security_id: str
    ex_date: date
    action_type: str
    severity: str  # "WARNING" | "MANUAL_REVIEW" | "ERROR"
    reason: str


@dataclass
class AdjustmentResult:
    adjusted_bars: pd.DataFrame
    flagged_issues: list[CorporateActionIssue]
    applied_actions_count: int
    skipped_unverified_count: int


class CorporateActionEngine:
    """Computes documented price-adjusted and total-return historical price series."""

    def __init__(
        self,
        actions: Iterable[CorporateActionRecord] | None = None,
        verify_market_continuity: bool = False,
        use_exchange_prev_close_for_demergers: bool = False,
    ) -> None:
        self.actions: list[CorporateActionRecord] = list(actions or [])
        self.verify_market_continuity = verify_market_continuity
        self.use_exchange_prev_close_for_demergers = use_exchange_prev_close_for_demergers

    def add_actions(self, actions: Iterable[CorporateActionRecord]) -> None:
        self.actions.extend(actions)

    def apply_adjustments(self, raw_bars: pd.DataFrame) -> AdjustmentResult:
        """Produce price-adjusted and total-return OHLCV while preserving original raw columns."""
        df = raw_bars.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df = df.sort_values(["security_id", "date"]).reset_index(drop=True)

        n_rows = len(df)
        price_adj_arr = np.ones(n_rows, dtype=float)
        tr_adj_arr = np.ones(n_rows, dtype=float)

        dates_arr = df["date"].to_numpy()
        closes_arr = df["close"].to_numpy(dtype=float)
        opens_arr = df["open"].to_numpy(dtype=float)
        has_prev_close = "prev_close" in df.columns
        prev_closes_arr = (
            df["prev_close"].to_numpy(dtype=float) if has_prev_close else np.full(n_rows, np.nan)
        )

        # Single O(N) hash index pass across all securities
        groups = df.groupby("security_id", sort=False).indices

        flagged: list[CorporateActionIssue] = []
        applied = 0
        skipped = 0

        actions_by_sec: dict[str, list[CorporateActionRecord]] = {}
        for act in self.actions:
            actions_by_sec.setdefault(act.security_id, []).append(act)

        for sec_id, sec_actions in actions_by_sec.items():
            sec_indices = groups.get(sec_id)
            if sec_indices is None or len(sec_indices) == 0:
                continue

            sec_dates = dates_arr[sec_indices]
            sec_closes = closes_arr[sec_indices]
            sec_opens = opens_arr[sec_indices]
            sec_prev_closes = prev_closes_arr[sec_indices]

            for act in sorted(sec_actions, key=lambda a: a.ex_date, reverse=True):
                if act.review_status == AdjustmentReviewStatus.REJECTED:
                    skipped += 1
                    continue

                # Locate split point strictly before ex_date using binary search (sorted dates)
                split_pos = int(np.searchsorted(sec_dates, act.ex_date, side="left"))

                if act.action_type in (
                    CorporateActionType.SYMBOL_CHANGE,
                    CorporateActionType.DELISTING,
                ):
                    applied += 1
                    continue

                if split_pos == 0:
                    continue

                prev_close = float(sec_closes[split_pos - 1])
                if prev_close <= 0 or not np.isfinite(prev_close):
                    flagged.append(
                        CorporateActionIssue(
                            action_id=act.action_id,
                            security_id=sec_id,
                            ex_date=act.ex_date,
                            action_type=act.action_type.value,
                            severity="ERROR",
                            reason=f"Invalid prior close ({prev_close}) before ex_date {act.ex_date}.",
                        )
                    )
                    skipped += 1
                    continue

                # Observed ex-date open & NSE published prev_close (if security traded on/after ex_date)
                ex_open = float(sec_opens[split_pos]) if split_pos < len(sec_opens) else np.nan
                ex_nse_prev = (
                    float(sec_prev_closes[split_pos])
                    if (split_pos < len(sec_prev_closes) and sec_dates[split_pos] == act.ex_date)
                    else np.nan
                )

                if act.review_status == AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED:
                    # Only if explicitly enabled AND NSE published an official adjusted PREVCLOSE on ex_date for a Demerger/Merger
                    if (
                        self.use_exchange_prev_close_for_demergers
                        and act.action_type in (CorporateActionType.DEMERGER, CorporateActionType.MERGER)
                        and np.isfinite(ex_nse_prev)
                        and 0.05 < (ex_nse_prev / prev_close) < 0.97
                        and np.isfinite(ex_open)
                        and abs(np.log(ex_open / ex_nse_prev)) < 0.25
                    ):
                        factor = ex_nse_prev / prev_close
                        prior_slice = sec_indices[:split_pos]
                        price_adj_arr[prior_slice] *= factor
                        tr_adj_arr[prior_slice] *= factor
                        applied += 1
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="WARNING",
                                reason=(
                                    f"Applied NSE Bhavcopy official ex-date PREVCLOSE factor ({factor:.4f}) "
                                    f"for {act.action_type.value}: {act.notes}"
                                ),
                            )
                        )
                        continue

                    flagged.append(
                        CorporateActionIssue(
                            action_id=act.action_id,
                            security_id=sec_id,
                            ex_date=act.ex_date,
                            action_type=act.action_type.value,
                            severity="MANUAL_REVIEW",
                            reason=f"Action marked MANUAL_REVIEW_REQUIRED: {act.notes or 'unverified terms'}",
                        )
                    )
                    skipped += 1
                    continue

                price_mult = 1.0
                tr_mult = 1.0

                if act.action_type == CorporateActionType.SPLIT:
                    if not act.numerator or not act.denominator or act.numerator <= 0 or act.denominator <= 0:
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason="Split missing valid numerator/denominator ratio.",
                            )
                        )
                        skipped += 1
                        continue
                    factor = act.denominator / act.numerator
                    price_mult = factor
                    tr_mult = factor

                elif act.action_type == CorporateActionType.BONUS:
                    if act.numerator is None or not act.denominator or act.numerator <= 0 or act.denominator <= 0:
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason="Bonus issue missing valid bonus:held ratio.",
                            )
                        )
                        skipped += 1
                        continue
                    factor = act.denominator / (act.denominator + act.numerator)
                    price_mult = factor
                    tr_mult = factor

                elif act.action_type == CorporateActionType.DIVIDEND:
                    if act.cash_amount is None or act.cash_amount < 0:
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason="Dividend missing valid non-negative cash_amount.",
                            )
                        )
                        skipped += 1
                        continue
                    if act.cash_amount >= prev_close * 0.50:
                        # Extraordinarily large dividend (>=50% of share price) — verify against market drop if enabled
                        if act.cash_amount >= prev_close or (
                            self.verify_market_continuity
                            and np.isfinite(ex_open)
                            and (ex_open / prev_close) > 0.92
                        ):
                            flagged.append(
                                CorporateActionIssue(
                                    action_id=act.action_id,
                                    security_id=sec_id,
                                    ex_date=act.ex_date,
                                    action_type=act.action_type.value,
                                    severity="MANUAL_REVIEW",
                                    reason=(
                                        f"Abnormal dividend ({act.cash_amount}) vs prior close ({prev_close}); "
                                        "requires manual verification."
                                    ),
                                )
                            )
                            skipped += 1
                            continue
                    price_mult = 1.0
                    tr_mult = (prev_close - act.cash_amount) / prev_close

                elif act.action_type == CorporateActionType.RIGHTS:
                    if (
                        not act.numerator
                        or not act.denominator
                        or act.subscription_price is None
                        or act.numerator <= 0
                        or act.denominator <= 0
                        or act.subscription_price < 0
                    ):
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason="Rights issue incomplete (requires numerator, denominator, subscription_price).",
                            )
                        )
                        skipped += 1
                        continue
                    terp = (
                        act.denominator * prev_close + act.numerator * act.subscription_price
                    ) / (act.denominator + act.numerator)
                    factor = terp / prev_close
                    if factor <= 0 or factor > 1.05:
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason=f"Abnormal TERP rights factor ({factor:.4f}); flagged for review.",
                            )
                        )
                        skipped += 1
                        continue
                    price_mult = factor
                    tr_mult = factor

                elif act.action_type in (CorporateActionType.DEMERGER, CorporateActionType.MERGER):
                    if act.entitlement_value_inr is not None and 0 < act.entitlement_value_inr < prev_close:
                        factor = (prev_close - act.entitlement_value_inr) / prev_close
                        price_mult = factor
                        tr_mult = factor
                    else:
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason=(
                                    f"Complex {act.action_type.value} lacks verified entitlement_value_inr; "
                                    "never silently invented — flagged for manual review."
                                ),
                            )
                        )
                        skipped += 1
                        continue

                # Cross-check parsed split/bonus/rights factor against actual market price continuity on ex_date
                if (
                    self.verify_market_continuity
                    and act.action_type in (CorporateActionType.SPLIT, CorporateActionType.BONUS, CorporateActionType.RIGHTS)
                    and price_mult != 1.0
                    and np.isfinite(ex_open)
                    and ex_open > 0
                ):
                    obs_ratio = ex_open / prev_close
                    err_with_adj = abs(np.log(obs_ratio / price_mult))
                    err_unadj = abs(np.log(obs_ratio))
                    if err_with_adj > 0.35 and err_unadj < err_with_adj:
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason=(
                                    f"Parsed {act.action_type.value} factor ({price_mult:.4f}) contradicts "
                                    f"observed raw ex-date open/prev_close ratio ({obs_ratio:.4f}); skipped."
                                ),
                            )
                        )
                        skipped += 1
                        continue

                prior_slice = sec_indices[:split_pos]
                price_adj_arr[prior_slice] *= price_mult
                tr_adj_arr[prior_slice] *= tr_mult
                applied += 1

        df["price_adj_factor"] = price_adj_arr
        df["tr_adj_factor"] = tr_adj_arr
        df["adj_open"] = df["open"] * price_adj_arr
        df["adj_high"] = df["high"] * price_adj_arr
        df["adj_low"] = df["low"] * price_adj_arr
        df["adj_close"] = df["close"] * price_adj_arr
        df["adj_volume"] = df["volume"] / price_adj_arr
        df["tr_close"] = df["close"] * tr_adj_arr

        return AdjustmentResult(
            adjusted_bars=df,
            flagged_issues=flagged,
            applied_actions_count=applied,
            skipped_unverified_count=skipped,
        )
