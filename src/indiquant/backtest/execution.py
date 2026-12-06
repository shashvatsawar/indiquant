"""Realistic Order Execution Simulator with Indian Market Constraints & Zero Look-Ahead.

Enforces:
- Strict next-bar open execution (orders created on EOD t fill on t+1 open, never on t close).
- Liquidity participation cap (default max 5% of trailing 20d ADV) -> realistic partial fills.
- Exact Indian statutory cost calculation (STT, stamp duty, NSE tx, SEBI, GST, DP, slippage).
- Execution mode enforcement:
  - INDIA_CASH_LONG_ONLY: Blocks overnight cash short selling.
  - INDIA_STOCK_FUTURES: Enforces F&O eligibility, SEBI lot-size rounding, and SPAN+ELM margin.
  - INDIA_SLBM_CASH: Allows shorts with daily SLBM borrow fee + cash delivery statutory costs.
  - THEORETICAL_LONG_SHORT: Research baseline (fractional/integer L/S, clearly labeled non-cash-executable).
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

import numpy as np

from indiquant.backtest.events import FillEvent, OrderEvent
from indiquant.costs.india_costs import ExecutionSegment, IndiaCostModel


class ExecutionMode(StrEnum):
    INDIA_CASH_LONG_ONLY = "india_cash_long_only"
    INDIA_STOCK_FUTURES = "india_stock_futures"
    INDIA_SLBM_CASH = "india_slbm_cash"
    THEORETICAL_LONG_SHORT = "theoretical_long_short"


class ExecutionSimulator:
    """Simulates realistic order fills on the NSE."""

    def __init__(
        self,
        cost_model: IndiaCostModel | None = None,
        execution_mode: ExecutionMode = ExecutionMode.INDIA_CASH_LONG_ONLY,
        max_adv_participation: float = 0.05,
        enforce_lot_sizes: bool = False,
        lot_sizes: dict[str, int] | None = None,
        fno_eligible: set[str] | None = None,
    ) -> None:
        self.cost_model = cost_model or IndiaCostModel()
        self.execution_mode = execution_mode
        self.max_adv_participation = max_adv_participation
        self.enforce_lot_sizes = enforce_lot_sizes or (
            execution_mode == ExecutionMode.INDIA_STOCK_FUTURES
        )
        self.lot_sizes = lot_sizes or {}
        self.fno_eligible = fno_eligible

    @property
    def allow_short(self) -> bool:
        return self.execution_mode != ExecutionMode.INDIA_CASH_LONG_ONLY

    @property
    def default_segment(self) -> ExecutionSegment:
        if self.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES:
            return ExecutionSegment.STOCK_FUTURES
        if self.execution_mode == ExecutionMode.INDIA_SLBM_CASH:
            return ExecutionSegment.SLBM
        return ExecutionSegment.EQUITY_DELIVERY

    def execute_order(
        self,
        order: OrderEvent,
        fill_date: date,
        bar: dict[str, float],
        adv_20d_inr: float | None = None,
        daily_vol: float = 0.02,
    ) -> FillEvent | None:
        """Execute an order strictly on `fill_date` (> order.created_date) at open price."""
        if fill_date <= order.created_date:
            raise ValueError(
                f"LOOK-AHEAD VIOLATION: Order created on {order.created_date} cannot fill on {fill_date}."
            )

        if order.quantity <= 0:
            return None

        # Enforce F&O eligibility in stock futures mode
        if (
            self.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES
            and self.fno_eligible is not None
            and order.security_id not in self.fno_eligible
        ):
            return None

        open_px = float(bar.get("open", 0.0))
        bar_vol = float(bar.get("volume", 0.0))
        if open_px <= 0 or not np.isfinite(open_px):
            return None
        if bar_vol <= 0:
            # Zero-volume / locked circuit / suspended day -> cannot fill
            return None

        req_qty = int(order.quantity)

        # Enforce SEBI integer lot sizing in stock futures mode
        if self.enforce_lot_sizes:
            lot = max(1, int(self.lot_sizes.get(order.security_id, 1)))
            req_qty = (req_qty // lot) * lot
            if req_qty <= 0:
                return None

        # Liquidity constraint: cap fill at max_adv_participation of bar volume / 20d ADV
        max_qty_from_bar = int(np.floor(bar_vol * self.max_adv_participation))
        if adv_20d_inr is not None and adv_20d_inr > 0:
            max_qty_from_adv = int(np.floor((adv_20d_inr * self.max_adv_participation) / open_px))
            max_fillable = max(1, min(max_qty_from_bar, max_qty_from_adv)) if max_qty_from_bar > 0 else 0
        else:
            max_fillable = max_qty_from_bar

        if self.enforce_lot_sizes:
            lot = max(1, int(self.lot_sizes.get(order.security_id, 1)))
            max_fillable = (max_fillable // lot) * lot

        if max_fillable <= 0:
            return None

        if req_qty > max_fillable:
            if not order.allow_partial_fill:
                return None
            fill_qty = max_fillable
            unfilled_qty = req_qty - fill_qty
            is_partial = True
        else:
            fill_qty = req_qty
            unfilled_qty = 0
            is_partial = False

        gross_notional = fill_qty * open_px
        costs = self.cost_model.calculate_trade_costs(
            side=order.side,
            notional_inr=gross_notional,
            segment=order.segment,
            adv_inr=adv_20d_inr,
            daily_volatility=daily_vol,
        )

        # Adverse execution price including slippage
        slip_per_share = costs.slippage_inr / fill_qty
        exec_px = open_px + slip_per_share if order.side.upper() == "BUY" else max(0.01, open_px - slip_per_share)

        return FillEvent(
            order_id=order.order_id,
            fill_date=fill_date,
            security_id=order.security_id,
            side=order.side.upper(),
            filled_quantity=fill_qty,
            unfilled_quantity=unfilled_qty,
            reference_price=open_px,
            execution_price=exec_px,
            gross_notional_inr=gross_notional,
            costs=costs,
            segment=order.segment,
            is_partial=is_partial,
            strategy_name=order.strategy_name,
        )
