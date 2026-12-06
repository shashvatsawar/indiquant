"""Domain data models for market data, security master, and corporate actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from typing import Any


class CorporateActionType(StrEnum):
    SPLIT = "SPLIT"
    BONUS = "BONUS"
    DIVIDEND = "DIVIDEND"
    RIGHTS = "RIGHTS"
    MERGER = "MERGER"
    DEMERGER = "DEMERGER"
    DELISTING = "DELISTING"
    SYMBOL_CHANGE = "SYMBOL_CHANGE"


class AdjustmentReviewStatus(StrEnum):
    VERIFIED = "VERIFIED"
    MANUAL_REVIEW_REQUIRED = "MANUAL_REVIEW_REQUIRED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class SecurityRecord:
    """Unique permanent security record anchored on permanent security_id & ISIN."""

    security_id: str          # Permanent internal UUID/ISIN-based ID (never changes on ticker rename)
    isin: str
    current_symbol: str
    company_name: str
    exchange: str = "NSE"
    series: str = "EQ"
    sector: str = "UNKNOWN"
    industry: str = "UNKNOWN"
    listing_date: date | None = None
    delisting_date: date | None = None
    is_fno_eligible: bool = False
    lot_size: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SymbolHistoryRecord:
    security_id: str
    symbol: str
    effective_from: date
    effective_to: date | None = None


@dataclass(frozen=True)
class IndexMembershipRecord:
    index_name: str
    security_id: str
    effective_from: date
    effective_to: date | None = None
    weight: float | None = None


@dataclass(frozen=True)
class TradingSuspensionRecord:
    security_id: str
    start_date: date
    end_date: date | None
    reason: str = "EXCHANGE_SUSPENSION"


@dataclass(frozen=True)
class CorporateActionRecord:
    """Immutable corporate action event record."""

    action_id: str
    security_id: str
    ex_date: date
    action_type: CorporateActionType
    # Quantitative parameters (depends on action_type):
    # SPLIT: numerator=new_shares, denominator=old_shares (e.g., 5-for-1 split -> 5 / 1 = 5.0)
    # BONUS: numerator=bonus_shares, denominator=held_shares (e.g., 1:1 bonus -> factor = (1+1)/1 = 2.0)
    # DIVIDEND: cash_amount per share in INR
    # RIGHTS: numerator=rights_shares, denominator=held_shares, subscription_price=issue price
    # MERGER/DEMERGER: entitlement_ratio, entitlement_value_inr (if verified)
    numerator: float | None = None
    denominator: float | None = None
    cash_amount: float | None = None
    subscription_price: float | None = None
    entitlement_ratio: float | None = None
    entitlement_value_inr: float | None = None
    new_symbol: str | None = None
    record_date: date | None = None
    source: str = "NSE"
    review_status: AdjustmentReviewStatus = AdjustmentReviewStatus.VERIFIED
    notes: str = ""


@dataclass(frozen=True)
class DatasetProvenance:
    """Tracks dataset version, source, survivorship status, and validation state."""

    dataset_id: str
    source_provider: str
    created_at: datetime
    start_date: date
    end_date: date
    num_securities: int
    num_rows: int
    survivorship_bias_free: bool
    includes_delisted: bool
    content_hash: str
    validation_approved: bool = False
