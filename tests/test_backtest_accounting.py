"""Unit tests for Backtesting Portfolio Accounting, Zero Look-Ahead, Partial Fills, and Corporate Actions."""

from __future__ import annotations

from datetime import date

import pytest

from indiquant.backtest.events import OrderEvent
from indiquant.backtest.execution import ExecutionMode, ExecutionSimulator
from indiquant.backtest.portfolio import Portfolio
from indiquant.costs.india_costs import ExecutionSegment, IndiaCostModel
from indiquant.data.models import CorporateActionRecord, CorporateActionType


def test_execution_simulator_enforces_zero_lookahead_and_partial_fills() -> None:
    sim = ExecutionSimulator(
        cost_model=IndiaCostModel(),
        execution_mode=ExecutionMode.INDIA_CASH_LONG_ONLY,
        max_adv_participation=0.05,
    )
    order = OrderEvent(
        order_id="O1",
        created_date=date(2024, 5, 10),
        security_id="INE001",
        side="BUY",
        quantity=10_000,
    )
    bar = {"open": 100.0, "close": 102.0, "volume": 50_000.0}

    # Attempting to fill on signal creation date MUST raise ValueError (zero look-ahead!)
    with pytest.raises(ValueError, match="LOOK-AHEAD VIOLATION"):
        sim.execute_order(order, fill_date=date(2024, 5, 10), bar=bar)

    # Next trading day open fills capped at 5% of 50,000 volume = 2,500 shares (partial fill!)
    fill = sim.execute_order(order, fill_date=date(2024, 5, 13), bar=bar)
    assert fill is not None
    assert fill.is_partial is True
    assert fill.filled_quantity == 2_500
    assert fill.unfilled_quantity == 7_500
    assert fill.execution_price > 100.0  # Adverse buy slippage


def test_portfolio_accounting_buy_sell_corporate_actions() -> None:
    port = Portfolio(initial_capital_inr=1_000_000.0)
    sim = ExecutionSimulator(cost_model=IndiaCostModel())

    buy_ord = OrderEvent("O1", date(2024, 1, 1), "INE001", "BUY", 100)
    buy_fill = sim.execute_order(buy_ord, date(2024, 1, 2), {"open": 1000.0, "volume": 100_000.0})
    assert buy_fill is not None
    port.apply_fill(buy_fill)

    assert port.positions["INE001"].quantity == 100
    assert port.cash < 1_000_000.0 - 100_000.0  # Reduced by notional + slippage + statutory costs
    assert port.gross_cash == pytest.approx(900_000.0)

    # Apply 2-for-1 split: 100 shares @ ~1000 -> 200 shares @ ~500
    port.apply_corporate_action(
        CorporateActionRecord("CA_S", "INE001", date(2024, 1, 3), CorporateActionType.SPLIT, numerator=2.0, denominator=1.0)
    )
    assert port.positions["INE001"].quantity == 200

    # Apply ₹10 cash dividend on 200 shares -> +₹2,000 cash
    cash_before_div = port.cash
    port.apply_corporate_action(
        CorporateActionRecord("CA_D", "INE001", date(2024, 1, 4), CorporateActionType.DIVIDEND, cash_amount=10.0)
    )
    assert port.cash == pytest.approx(cash_before_div + 2000.0)
    assert port.total_dividends_inr == pytest.approx(2000.0)

    # Sell all 200 shares at ₹600 open (profitable trade)
    sell_ord = OrderEvent("O2", date(2024, 1, 5), "INE001", "SELL", 200)
    sell_fill = sim.execute_order(sell_ord, date(2024, 1, 8), {"open": 600.0, "volume": 100_000.0})
    assert sell_fill is not None
    port.apply_fill(sell_fill)

    assert "INE001" not in port.positions
    assert port.nav > 1_000_000.0  # Made ~₹20,000 + ₹2,000 div minus Indian statutory costs
    assert port.gross_nav > port.nav  # Costs strictly create drag between gross and net NAV
    assert len(port._closed_trade_pnls) == 1
    assert port._closed_trade_pnls[0] > 0


def test_stock_futures_lot_size_and_fno_eligibility_enforced() -> None:
    sim = ExecutionSimulator(
        cost_model=IndiaCostModel(),
        execution_mode=ExecutionMode.INDIA_STOCK_FUTURES,
        lot_sizes={"FNO_STOCK": 1000},
        fno_eligible={"FNO_STOCK"},
    )
    # Non-F&O stock must be rejected
    bad_ord = OrderEvent("O1", date(2024, 1, 1), "SMALLCAP", "SELL", 500, segment=ExecutionSegment.STOCK_FUTURES)
    assert sim.execute_order(bad_ord, date(2024, 1, 2), {"open": 200.0, "volume": 500_000.0}) is None

    # Order smaller than 1 SEBI lot (1000 shares) must be rejected
    tiny_ord = OrderEvent("O2", date(2024, 1, 1), "FNO_STOCK", "SELL", 600, segment=ExecutionSegment.STOCK_FUTURES)
    assert sim.execute_order(tiny_ord, date(2024, 1, 2), {"open": 1500.0, "volume": 500_000.0}) is None

    # 1500 shares rounds down to exact 1 lot = 1000 shares
    ok_ord = OrderEvent("O3", date(2024, 1, 1), "FNO_STOCK", "SELL", 1500, segment=ExecutionSegment.STOCK_FUTURES)
    fill = sim.execute_order(ok_ord, date(2024, 1, 2), {"open": 1500.0, "volume": 500_000.0})
    assert fill is not None
    assert fill.filled_quantity == 1000
