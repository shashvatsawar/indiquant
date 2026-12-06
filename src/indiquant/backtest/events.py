"""Typed events for the event-driven backtesting architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from indiquant.costs.india_costs import CostBreakdown, ExecutionSegment


@dataclass(frozen=True)
class MarketEvent:
    trade_date: date
    bars: dict[str, dict[str, float]]  # security_id -> {open, high, low, close, volume, turnover, ...}


@dataclass(frozen=True)
class SignalEvent:
    signal_date: date
    strategy_name: str
    target_weights: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderEvent:
    order_id: str
    created_date: date          # Signal date (EOD t) — MUST NOT execute before t+1!
    security_id: str
    side: str                   # "BUY" | "SELL"
    quantity: int               # Positive integer share/contract count
    segment: ExecutionSegment = ExecutionSegment.EQUITY_DELIVERY
    allow_partial_fill: bool = True
    strategy_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FillEvent:
    order_id: str
    fill_date: date
    security_id: str
    side: str
    filled_quantity: int
    unfilled_quantity: int
    reference_price: float      # Market open price before slippage
    execution_price: float      # Slippage-adjusted fill price
    gross_notional_inr: float
    costs: CostBreakdown
    segment: ExecutionSegment
    is_partial: bool = False
    strategy_name: str = ""
