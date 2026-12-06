"""Event-Driven Portfolio Accounting Engine (Cash, Positions, Corporate Actions, Margin, Costs)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from indiquant.backtest.events import FillEvent
from indiquant.data.models import CorporateActionRecord, CorporateActionType


@dataclass
class Position:
    security_id: str
    quantity: int = 0          # >0 long, <0 short
    avg_price: float = 0.0
    last_price: float = 0.0
    realized_pnl: float = 0.0

    @property
    def market_value(self) -> float:
        return self.quantity * self.last_price

    @property
    def unrealized_pnl(self) -> float:
        return self.quantity * (self.last_price - self.avg_price)


@dataclass
class PortfolioSnapshot:
    trade_date: date
    cash: float
    gross_cash: float          # Counterfactual cash without transaction/slippage/carry costs
    market_value: float
    nav: float
    gross_nav: float
    gross_exposure: float
    net_exposure: float
    leverage: float
    num_positions: int
    daily_turnover_inr: float
    daily_cost_inr: float
    margin_used_inr: float


class Portfolio:
    """Maintains exact double-entry-style cash, share quantities, corporate actions, and NAV."""

    def __init__(
        self,
        initial_capital_inr: float = 1_000_000.0,
        margin_rate: float = 1.0,
    ) -> None:
        self.initial_capital = float(initial_capital_inr)
        self.cash: float = float(initial_capital_inr)
        self.gross_cash: float = float(initial_capital_inr)
        self.margin_rate: float = float(margin_rate)
        self.positions: dict[str, Position] = {}
        self.fills: list[FillEvent] = []
        self.snapshots: list[PortfolioSnapshot] = []
        self.total_brokerage_inr: float = 0.0
        self.total_stt_inr: float = 0.0
        self.total_stamp_duty_inr: float = 0.0
        self.total_exchange_sebi_gst_inr: float = 0.0
        self.total_dp_inr: float = 0.0
        self.total_slippage_inr: float = 0.0
        self.total_carry_rollover_inr: float = 0.0
        self.total_dividends_inr: float = 0.0
        self._daily_turnover: float = 0.0
        self._daily_cost: float = 0.0
        self._closed_trade_pnls: list[float] = []

    def update_market_prices(self, prices: dict[str, float]) -> None:
        for sec_id, pos in self.positions.items():
            if sec_id in prices and np.isfinite(prices[sec_id]) and prices[sec_id] > 0:
                pos.last_price = float(prices[sec_id])

    def apply_fill(self, fill: FillEvent) -> None:
        """Update cash, position quantity, average cost, realized P&L, and cost ledgers."""
        sec_id = fill.security_id
        qty_delta = fill.filled_quantity if fill.side == "BUY" else -fill.filled_quantity
        pos = self.positions.get(sec_id)
        if pos is None:
            pos = Position(security_id=sec_id, quantity=0, avg_price=0.0, last_price=fill.reference_price)
            self.positions[sec_id] = pos

        old_qty = pos.quantity
        new_qty = old_qty + qty_delta

        # Realized P&L calculation on position reduction or flip
        if old_qty != 0 and np.sign(old_qty) != np.sign(qty_delta):
            closed_qty = min(abs(old_qty), abs(qty_delta))
            pnl_per_share = (
                (fill.execution_price - pos.avg_price)
                if old_qty > 0
                else (pos.avg_price - fill.execution_price)
            )
            trade_pnl = closed_qty * pnl_per_share - fill.costs.explicit_statutory_and_broker_inr
            pos.realized_pnl += trade_pnl
            self._closed_trade_pnls.append(trade_pnl)

            if new_qty == 0:
                pos.avg_price = 0.0
            elif np.sign(new_qty) != np.sign(old_qty):
                # Position flipped direction
                pos.avg_price = fill.execution_price
        else:
            # Adding to existing position or opening new position
            if new_qty != 0:
                pos.avg_price = (
                    (abs(old_qty) * pos.avg_price + abs(qty_delta) * fill.execution_price)
                    / abs(new_qty)
                )

        pos.quantity = new_qty
        pos.last_price = fill.reference_price

        if pos.quantity == 0:
            del self.positions[sec_id]

        # Cash flow accounting:
        # BUY reduces cash by execution_price * qty + explicit statutory/brokerage costs
        # SELL increases cash by execution_price * qty - explicit statutory/brokerage costs
        explicit_cost = fill.costs.explicit_statutory_and_broker_inr
        if fill.side == "BUY":
            self.cash -= fill.filled_quantity * fill.execution_price + explicit_cost
            self.gross_cash -= fill.filled_quantity * fill.reference_price
        else:
            self.cash += fill.filled_quantity * fill.execution_price - explicit_cost
            self.gross_cash += fill.filled_quantity * fill.reference_price

        self.total_brokerage_inr += fill.costs.brokerage_inr
        self.total_stt_inr += fill.costs.stt_inr
        self.total_stamp_duty_inr += fill.costs.stamp_duty_inr
        self.total_exchange_sebi_gst_inr += (
            fill.costs.exchange_tx_inr + fill.costs.sebi_fee_inr + fill.costs.gst_inr
        )
        self.total_dp_inr += fill.costs.dp_charge_inr
        self.total_slippage_inr += fill.costs.slippage_inr

        self._daily_turnover += fill.gross_notional_inr
        self._daily_cost += fill.costs.total_cost_inr
        self.fills.append(fill)

    def apply_corporate_action(self, action: CorporateActionRecord, delisting_recovery_pct: float = 0.90) -> None:
        """Apply ex-date corporate action directly to open raw-share positions."""
        pos = self.positions.get(action.security_id)
        if pos is None or pos.quantity == 0:
            return

        if action.action_type == CorporateActionType.SPLIT and action.numerator and action.denominator:
            ratio = action.numerator / action.denominator
            pos.quantity = int(round(pos.quantity * ratio))
            pos.avg_price = pos.avg_price / ratio
            pos.last_price = pos.last_price / ratio

        elif action.action_type == CorporateActionType.BONUS and action.numerator and action.denominator:
            ratio = (action.denominator + action.numerator) / action.denominator
            pos.quantity = int(round(pos.quantity * ratio))
            pos.avg_price = pos.avg_price / ratio
            pos.last_price = pos.last_price / ratio

        elif action.action_type == CorporateActionType.DIVIDEND and action.cash_amount:
            # Longs receive cash dividend; shorts pay cash dividend
            div_cash = pos.quantity * float(action.cash_amount)
            self.cash += div_cash
            self.gross_cash += div_cash
            self.total_dividends_inr += div_cash

        elif action.action_type == CorporateActionType.DELISTING:
            # Liquidate delisted stock at last known price * conservative recovery factor
            exit_px = pos.last_price * delisting_recovery_pct
            proceeds = pos.quantity * exit_px
            pnl = pos.quantity * (exit_px - pos.avg_price)
            self._closed_trade_pnls.append(pnl)
            self.cash += proceeds
            self.gross_cash += proceeds
            del self.positions[action.security_id]

    def charge_carry_or_rollover(self, amount_inr: float) -> None:
        if amount_inr <= 0:
            return
        self.cash -= amount_inr
        self.total_carry_rollover_inr += amount_inr
        self._daily_cost += amount_inr

    @property
    def market_value(self) -> float:
        return float(sum(p.market_value for p in self.positions.values()))

    @property
    def gross_notional(self) -> float:
        return float(sum(abs(p.market_value) for p in self.positions.values()))

    @property
    def short_notional(self) -> float:
        return float(sum(abs(p.market_value) for p in self.positions.values() if p.quantity < 0))

    @property
    def nav(self) -> float:
        return float(self.cash + self.market_value)

    @property
    def gross_nav(self) -> float:
        return float(self.gross_cash + self.market_value)

    @property
    def margin_used(self) -> float:
        return float(self.gross_notional * self.margin_rate)

    def record_snapshot(self, trade_date: date) -> PortfolioSnapshot:
        nav = self.nav
        denom = max(abs(nav), 1.0)
        gross_exp = self.gross_notional / denom
        net_exp = self.market_value / denom
        snap = PortfolioSnapshot(
            trade_date=trade_date,
            cash=self.cash,
            gross_cash=self.gross_cash,
            market_value=self.market_value,
            nav=nav,
            gross_nav=self.gross_nav,
            gross_exposure=gross_exp,
            net_exposure=net_exp,
            leverage=gross_exp,
            num_positions=len(self.positions),
            daily_turnover_inr=self._daily_turnover,
            daily_cost_inr=self._daily_cost,
            margin_used_inr=self.margin_used,
        )
        self.snapshots.append(snap)
        self._daily_turnover = 0.0
        self._daily_cost = 0.0
        return snap

    def cost_breakdown_summary(self) -> dict[str, float]:
        return {
            "brokerage_inr": self.total_brokerage_inr,
            "stt_inr": self.total_stt_inr,
            "stamp_duty_inr": self.total_stamp_duty_inr,
            "exchange_sebi_gst_inr": self.total_exchange_sebi_gst_inr,
            "dp_charges_inr": self.total_dp_inr,
            "slippage_inr": self.total_slippage_inr,
            "carry_rollover_inr": self.total_carry_rollover_inr,
            "total_costs_inr": (
                self.total_brokerage_inr
                + self.total_stt_inr
                + self.total_stamp_duty_inr
                + self.total_exchange_sebi_gst_inr
                + self.total_dp_inr
                + self.total_slippage_inr
                + self.total_carry_rollover_inr
            ),
        }
