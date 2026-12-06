"""Integration tests for Analytics, Portfolio Comparison, Experiment Tracker, Paper Trading & HTML Dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest

from indiquant.analytics.metrics import compute_performance_metrics
from indiquant.analytics.portfolio_compare import compare_and_combine_strategies
from indiquant.backtest.engine import BacktestConfig, BacktestEngine
from indiquant.backtest.execution import ExecutionMode
from indiquant.data.validation import DataValidationEngine
from indiquant.experiments.tracker import ExperimentTracker
from indiquant.paper_trading.runner import PaperTradingConfig, PaperTradingEngine
from indiquant.reporting.html_report import generate_research_dashboard_html
from indiquant.risk.engine import RiskConfig
from indiquant.strategies.momentum import CrossSectionalMomentumStrategy, MomentumConfig
from indiquant.strategies.trend import TimeSeriesTrendStrategy, TrendConfig


def test_full_analytics_experiment_tracker_paper_trading_and_dashboard(
    synthetic_market_fixture, tmp_path: Path
) -> None:
    bars = synthetic_market_fixture["bars"]
    sm = synthetic_market_fixture["security_master"]
    bench = synthetic_market_fixture["benchmark"]
    days = synthetic_market_fixture["days"]

    # 1. Data validation report
    dq_report = DataValidationEngine().validate(
        df=bars,
        dataset_id="test_fixture_v1",
        source_provider="test_synthetic_fixture",
        survivorship_bias_free=True,
        security_master=sm,
    )
    assert dq_report.approved_for_investment_grade is True

    # 2. Run 2 strategies & compare portfolio combination
    risk_cfg = RiskConfig(max_single_position_weight=0.20, max_sector_weight=0.50)
    eng = BacktestEngine(BacktestConfig(initial_capital_inr=1_000_000.0), risk_config=risk_cfg)

    res_mom = eng.run(
        CrossSectionalMomentumStrategy(MomentumConfig(lookback_days=126, skip_recent_days=21, top_n=6, min_history_days=130)),
        bars,
        security_master=sm,
        benchmark_series=bench,
    )
    res_trend = eng.run(
        TimeSeriesTrendStrategy(TrendConfig(fast_ma_days=20, slow_ma_days=60, breakout_entry_days=20, breakout_exit_days=10)),
        bars,
        security_master=sm,
        benchmark_series=bench,
    )

    m_mom = compute_performance_metrics(res_mom, benchmarks={"NIFTY50_TRI": bench})
    m_trend = compute_performance_metrics(res_trend, benchmarks={"NIFTY50_TRI": bench})
    assert "NIFTY50_TRI" in m_mom.benchmark_comparisons
    assert "CASH_TBILL" in m_mom.benchmark_comparisons
    assert m_mom.result_type == "HISTORICAL_BACKTEST"

    comp = compare_and_combine_strategies(
        {"momentum": res_mom, "trend": res_trend},
        benchmark_series=bench,
    )
    assert comp.diversification_ratio >= 1.0
    assert comp.correlation_matrix.shape == (2, 2)

    # 3. Experiment Tracker
    tracker = ExperimentTracker(tmp_path / "exp.db", tmp_path / "exp_artifacts")
    rec = tracker.log_experiment(
        strategy_name="cross_sectional_momentum",
        strategy_version="1.0.0",
        dataset_id="test_fixture_v1",
        dataset_version_hash="abc12345",
        execution_mode=ExecutionMode.INDIA_CASH_LONG_ONLY.value,
        parameters={"lookback_days": 126, "top_n": 6},
        train_period="2021-01-01..2022-12-31",
        test_period="2023-01-01..2024-06-28",
        cost_assumptions={"stt_pct": 0.001, "slippage_bps": 10.0},
        metrics=m_mom.to_dict(),
    )
    listed = tracker.list_experiments()
    assert len(listed) == 1
    assert listed[0].experiment_id == rec.experiment_id

    # 4. Paper Trading Engine: hard live-broker safety lock + multi-day cycle
    with pytest.raises(RuntimeError, match="HARD SAFETY BLOCK"):
        PaperTradingConfig(live_broker_enabled=True, state_dir=tmp_path / "paper_bad")

    paper = PaperTradingEngine(
        PaperTradingConfig(initial_capital_inr=1_000_000.0, state_dir=tmp_path / "paper"),
        risk_config=risk_cfg,
    )
    paper_strat = CrossSectionalMomentumStrategy(
        MomentumConfig(lookback_days=126, skip_recent_days=21, top_n=6, min_history_days=130)
    )
    # Run 5 consecutive daily paper cycles after warm-up
    for d in days[200:205]:
        out = paper.run_daily_cycle(
            trade_date=d,
            bars_up_to_date=bars,
            strategy=paper_strat,
            security_master=sm,
            data_validation_passed=True,
            benchmark_series=bench,
        )
        assert out["status"] == "OK"
    assert (tmp_path / "paper" / "paper_state.json").exists()
    assert len(paper.daily_pnl_ledger) == 5

    # Data quality fail halts paper cycle cleanly
    halted_out = paper.run_daily_cycle(
        trade_date=days[205],
        bars_up_to_date=bars,
        strategy=paper_strat,
        security_master=sm,
        data_validation_passed=False,
    )
    assert halted_out["status"] == "HALTED_DATA_QUALITY"

    # 5. Interactive HTML Research Dashboard
    html_path = generate_research_dashboard_html(
        output_path=tmp_path / "dashboard.html",
        results={"momentum": res_mom, "trend": res_trend},
        metrics={"momentum": m_mom, "trend": m_trend},
        comparison=comp,
        quality_report=dq_report,
        experiments=listed,
        benchmark_series=bench,
    )
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "HISTORICAL BACKTEST SIMULATIONS" in html_text
    assert "Data Quality" in html_text
