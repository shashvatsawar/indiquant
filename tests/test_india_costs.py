"""Unit tests for Indian equity statutory transaction costs, futures, and SLBM."""

from __future__ import annotations

from pathlib import Path

import pytest

from indiquant.costs.india_costs import ExecutionSegment, IndiaCostModel


def test_indian_equity_delivery_statutory_costs_exact() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "costs_india.yaml"
    model = IndiaCostModel.from_yaml(cfg_path)

    # ₹1,00,000 Buy in Equity Delivery
    buy = model.calculate_trade_costs("BUY", 100_000.0, ExecutionSegment.EQUITY_DELIVERY, adv_inr=None)
    assert buy.stt_inr == pytest.approx(100.0)          # 0.1%
    assert buy.stamp_duty_inr == pytest.approx(15.0)    # 0.015%
    assert buy.exchange_tx_inr == pytest.approx(2.97)   # 0.00297%
    assert buy.sebi_fee_inr == pytest.approx(0.10)      # 0.0001%
    assert buy.gst_inr == pytest.approx(0.18 * (2.97 + 0.10))
    assert buy.dp_charge_inr == 0.0                     # DP only on sell
    assert buy.slippage_inr == pytest.approx(100.0)     # 10 bps base

    # ₹1,00,000 Sell in Equity Delivery
    sell = model.calculate_trade_costs("SELL", 100_000.0, ExecutionSegment.EQUITY_DELIVERY, adv_inr=None)
    assert sell.stt_inr == pytest.approx(100.0)         # 0.1%
    assert sell.stamp_duty_inr == 0.0                   # Buy-side only
    assert sell.dp_charge_inr == pytest.approx(15.93)   # CDSL/NSDL DP charge


def test_stock_futures_and_slbm_costs() -> None:
    model = IndiaCostModel()
    fut_sell = model.calculate_trade_costs("SELL", 1_500_000.0, ExecutionSegment.STOCK_FUTURES)
    assert fut_sell.stt_inr == pytest.approx(750.0)     # 0.05% Finance Act futures STT
    assert fut_sell.brokerage_inr == pytest.approx(20.0)  # Capped at ₹20 flat

    roll = model.calculate_futures_rollover_cost(3_000_000.0)
    assert roll == pytest.approx(3600.0)  # 12 bps on ₹30L gross notional

    daily_borrow = model.calculate_daily_slbm_borrow_cost(500_000.0)
    assert daily_borrow > 0.0
