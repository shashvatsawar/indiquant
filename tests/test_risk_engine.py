"""Unit tests for the centralized RiskEngine governance controls."""

from __future__ import annotations

import pandas as pd
import pytest

from indiquant.risk.engine import RiskConfig, RiskEngine


def test_risk_engine_position_sector_short_and_drawdown_controls() -> None:
    cfg = RiskConfig(
        max_single_position_weight=0.10,
        max_sector_weight=0.25,
        soft_drawdown_threshold=0.15,
        soft_drawdown_scale=0.50,
        hard_drawdown_halt=0.30,
        daily_loss_limit_pct=0.04,
        vol_targeting_enabled=False,
        min_position_value_inr=10_000.0,
    )
    engine = RiskEngine(cfg)
    engine.reset(initial_nav=1_000_000.0)

    # Propose oversized positions + sector concentration + illegal cash short
    raw = {"A": 0.25, "B": 0.20, "C": 0.20, "D": -0.15}
    sectors = {"A": "IT", "B": "IT", "C": "IT", "D": "BANKING"}
    dec = engine.evaluate_targets(raw, current_nav=1_000_000.0, sector_map=sectors, allow_short=False)

    assert not dec.halted
    assert "D" not in dec.approved_weights  # Overnight cash short blocked
    assert all(w <= 0.10 + 1e-9 for w in dec.approved_weights.values())
    assert sum(dec.approved_weights.values()) <= 0.25 + 1e-9  # IT sector capped at 25%

    # Soft drawdown at 18% (NAV = 820,000 vs peak 1,000,000) scales weights by 50%
    dec_soft = engine.evaluate_targets(
        {"A": 0.10, "E": 0.10},
        current_nav=820_000.0,
        sector_map={"A": "IT", "E": "PHARMA"},
        allow_short=False,
    )
    assert not dec_soft.halted
    assert dec_soft.drawdown_scalar == pytest.approx(0.50)
    assert dec_soft.approved_weights["A"] == pytest.approx(0.05)

    # Hard drawdown halt at 32% (NAV = 680,000) flattens portfolio & triggers emergency halt
    dec_hard = engine.evaluate_targets({"A": 0.10}, current_nav=680_000.0)
    assert dec_hard.halted is True
    assert dec_hard.approved_weights == {}


def test_risk_engine_daily_loss_limit_and_manual_kill_switch() -> None:
    engine = RiskEngine(RiskConfig(daily_loss_limit_pct=0.04, vol_targeting_enabled=False))
    engine.reset(1_000_000.0)

    # -5% daily return breaches 4% daily loss limit
    rets = pd.Series([0.005, -0.05])
    dec = engine.evaluate_targets({"A": 0.10}, current_nav=950_000.0, recent_portfolio_returns=rets)
    assert dec.halted is True
    assert dec.approved_weights == {}

    # Manual kill switch permanently halts until reset
    engine.reset(1_000_000.0)
    engine.trigger_manual_halt("Operator emergency stop")
    dec2 = engine.evaluate_targets({"A": 0.10}, current_nav=1_000_000.0)
    assert dec2.halted is True
    assert "Operator emergency stop" in (dec2.halt_reason or "")
