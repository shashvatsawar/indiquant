"""Corporate Actions Engine for Indian Equities.

Supports:
- Stock splits (face-value splits)
- Bonus issues
- Cash dividends (separate Total-Return series vs Price-Adjusted series)
- Rights issues (standard TERP adjustment when subscription price & ratio are verified)
- Mergers & Demergers (computes adjustment when verified entitlement exists; otherwise flags for manual review)
- Delistings & Symbol changes

Strict invariant:
- Raw OHLCV columns are NEVER mutated or overwritten.
- Never silently invents corporate action adjustments for ambiguous/unverified events.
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

    def __init__(self, actions: Iterable[CorporateActionRecord] | None = None) -> None:
        self.actions: list[CorporateActionRecord] = list(actions or [])

    def add_actions(self, actions: Iterable[CorporateActionRecord]) -> None:
        self.actions.extend(actions)

    def apply_adjustments(self, raw_bars: pd.DataFrame) -> AdjustmentResult:
        """Produce price-adjusted and total-return OHLCV while preserving original raw columns.

        Returns:
            AdjustmentResult containing:
              - raw columns: open, high, low, close, volume
              - price-adjusted columns (splits, bonus, rights, verified demerger): adj_open..adj_close, adj_volume, price_adj_factor
              - total-return column (price-adjusted + reinvested cash dividends): tr_close, tr_adj_factor
              - flagged_issues: list of complex or unverified events requiring manual review
        """
        df = raw_bars.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df = df.sort_values(["security_id", "date"]).reset_index(drop=True)

        df["price_adj_factor"] = 1.0
        df["tr_adj_factor"] = 1.0

        flagged: list[CorporateActionIssue] = []
        applied = 0
        skipped = 0

        actions_by_sec: dict[str, list[CorporateActionRecord]] = {}
        for act in self.actions:
            actions_by_sec.setdefault(act.security_id, []).append(act)

        for sec_id, sec_actions in actions_by_sec.items():
            sec_mask = df["security_id"] == sec_id
            if not sec_mask.any():
                continue

            sec_indices = df.index[sec_mask].to_numpy()
            sec_dates = df.loc[sec_indices, "date"].to_numpy()
            sec_closes = df.loc[sec_indices, "close"].to_numpy(dtype=float)

            # Process corporate actions in reverse chronological order (standard backward adjustment)
            for act in sorted(sec_actions, key=lambda a: a.ex_date, reverse=True):
                if act.review_status == AdjustmentReviewStatus.REJECTED:
                    skipped += 1
                    continue

                if act.review_status == AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED:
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

                if act.action_type in (
                    CorporateActionType.SYMBOL_CHANGE,
                    CorporateActionType.DELISTING,
                ):
                    # Handled by SecurityMaster & Backtest portfolio liquidation; no price scaling
                    applied += 1
                    continue

                # Mask of bars strictly BEFORE ex_date
                prior_positions = np.where(sec_dates < act.ex_date)[0]
                if len(prior_positions) == 0:
                    continue
                prior_idx = sec_indices[prior_positions]
                prev_close = float(sec_closes[prior_positions[-1]])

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
                    # e.g., 5-for-1 split: old price divided by 5 => multiply prior prices by 1/5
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
                    # e.g., 1:1 bonus => holder has (1 + 1)/1 = 2 shares => factor = denom / (denom + num)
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
                    if act.cash_amount >= prev_close:
                        flagged.append(
                            CorporateActionIssue(
                                action_id=act.action_id,
                                security_id=sec_id,
                                ex_date=act.ex_date,
                                action_type=act.action_type.value,
                                severity="MANUAL_REVIEW",
                                reason=(
                                    f"Dividend cash_amount ({act.cash_amount}) >= prior close ({prev_close}); "
                                    "requires manual verification."
                                ),
                            )
                        )
                        skipped += 1
                        continue
                    # Cash dividend adjusts TOTAL RETURN ONLY, NOT price-adjusted series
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
                    # Theoretical Ex-Rights Price (TERP)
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
                    # Apply ONLY if verified entitlement value is explicitly provided and valid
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

                df.loc[prior_idx, "price_adj_factor"] *= price_mult
                df.loc[prior_idx, "tr_adj_factor"] *= tr_mult
                applied += 1

        # Compute price-adjusted OHLCV (splits, bonuses, rights, verified demergers)
        df["adj_open"] = df["open"] * df["price_adj_factor"]
        df["adj_high"] = df["high"] * df["price_adj_factor"]
        df["adj_low"] = df["low"] * df["price_adj_factor"]
        df["adj_close"] = df["close"] * df["price_adj_factor"]
        df["adj_volume"] = df["volume"] / df["price_adj_factor"]

        # Compute total-return close (price adjustments + reinvested dividends)
        df["tr_close"] = df["close"] * df["tr_adj_factor"]

        return AdjustmentResult(
            adjusted_bars=df,
            flagged_issues=flagged,
            applied_actions_count=applied,
            skipped_unverified_count=skipped,
        )
