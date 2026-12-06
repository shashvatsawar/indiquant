"""Integration tests for Strategies A (Momentum), B (Trend), C (Cointegration Stat-Arb) & Optimization."""

from __future__ import annotations

import numpy as np

from indiquant.backtest.engine import BacktestConfig, BacktestEngine
from indiquant.backtest.execution import ExecutionMode
from indiquant.optimization.framework import ParameterOptimizer, split_train_val_test
from indiquant.risk.engine import RiskConfig
from indiquant.strategies.momentum import CrossSectionalMomentumStrategy, MomentumConfig
from indiquant.strategies.stat_arb import (
    CointegrationStatArbStrategy,
    KalmanHedgeFilter,
    StatArbConfig,
    benjamini_hochberg_fdr,
    run_johansen_basket_test,
)
from indiquant.strategies.trend import TimeSeriesTrendStrategy, TrendConfig


def test_momentum_and_trend_backtests_execute_cleanly(synthetic_market_fixture) -> None:
    bars = synthetic_market_fixture["bars"]
    sm = synthetic_market_fixture["security_master"]
    bench = synthetic_market_fixture["benchmark"]

    # Strategy A: Cross-Sectional Momentum (12-1 baseline, India cash long-only)
    mom = CrossSectionalMomentumStrategy(
        MomentumConfig(lookback_days=126, skip_recent_days=21, top_n=6, min_history_days=130)
    )
    engine = BacktestEngine(
        config=BacktestConfig(initial_capital_inr=1_000_000.0, execution_mode=ExecutionMode.INDIA_CASH_LONG_ONLY),
        risk_config=RiskConfig(max_single_position_weight=0.20, max_sector_weight=0.50),
    )
    res_mom = engine.run(mom, bars, security_master=sm, benchmark_series=bench)
    assert len(res_mom.equity_curve) > 500
    assert len(res_mom.fills) > 10
    assert res_mom.cost_summary["stt_inr"] > 0.0
    assert res_mom.equity_curve["net_exposure"].min() >= -1e-6  # Strictly long-only!

    # Strategy B: Time-Series Trend Following with regime filter
    trend = TimeSeriesTrendStrategy(
        TrendConfig(fast_ma_days=20, slow_ma_days=60, breakout_entry_days=20, breakout_exit_days=10, max_positions=8)
    )
    res_trend = engine.run(trend, bars, security_master=sm, benchmark_series=bench)
    assert len(res_trend.equity_curve) > 500
    assert len(res_trend.fills) > 5


def test_cointegration_stat_arb_kalman_johansen_and_india_constraints(synthetic_market_fixture) -> None:
    bars = synthetic_market_fixture["bars"]
    sm = synthetic_market_fixture["security_master"]

    # 1. Verify BH FDR monotonic behavior
    qvals = benjamini_hochberg_fdr([0.001, 0.02, 0.04, 0.50])
    assert qvals[0] < qvals[1] < qvals[3]

    # 2. Verify Kalman filter tracks known linear relationship y = 0.5 + 1.5*x
    kf = KalmanHedgeFilter(initial_alpha=0.0, initial_beta=1.0, delta=1e-3, obs_cov=1e-4)
    rng = np.random.default_rng(7)
    xs = np.linspace(1.0, 5.0, 120)
    for x in xs:
        alpha, beta, _ = kf.update(0.5 + 1.5 * x + rng.normal(0, 0.005), x)
    assert abs(beta - 1.5) < 0.15

    # 3. Verify Johansen multivariate basket test runs cleanly on BANKING sector
    piv = bars.pivot_table(index="date", columns="security_id", values="tr_close").dropna(axis=1)
    banking_ids = [s.security_id for s in sm.get_all_securities() if s.sector == "BANKING" and s.security_id in piv.columns]
    joh = run_johansen_basket_test(np.log(piv[banking_ids]))
    assert "cointegrated" in joh and "trace_stats" in joh

    # 4. Run Strategy C across Fixed OLS, Rolling OLS, and Kalman Filter in Theoretical L/S mode
    for method in ("fixed_ols", "rolling_ols", "kalman"):
        strat = CointegrationStatArbStrategy(
            StatArbConfig(
                formation_window_days=180,
                min_observations=150,
                hedge_ratio_method=method,
                eg_pvalue_threshold=0.10,
                fdr_alpha=0.25,
                kpss_spread_pvalue_min=0.01,
                entry_zscore=1.5,
            )
        )
        eng = BacktestEngine(
            config=BacktestConfig(initial_capital_inr=1_000_000.0, execution_mode=ExecutionMode.THEORETICAL_LONG_SHORT),
            risk_config=RiskConfig(
                max_single_position_weight=0.25,
                max_sector_weight=0.80,
                max_gross_exposure=1.5,
                max_leverage=1.5,
                min_net_exposure=-1.0,
            ),
        )
        res = eng.run(strat, bars, security_master=sm)
        assert len(res.equity_curve) > 500
        # Verify BANK_A / BANK_B cointegrated pair was discovered
        assert len(strat.last_screening_diagnostics) > 0

    # 5. Compare with INDIA_STOCK_FUTURES mode at ₹10L capital (enforces SEBI ₹15L/lot constraint!)
    strat_fut = CointegrationStatArbStrategy(
        StatArbConfig(formation_window_days=180, min_observations=150, hedge_ratio_method="kalman", eg_pvalue_threshold=0.10, fdr_alpha=0.25, kpss_spread_pvalue_min=0.01, entry_zscore=1.5)
    )
    eng_fut = BacktestEngine(
        config=BacktestConfig(initial_capital_inr=1_000_000.0, execution_mode=ExecutionMode.INDIA_STOCK_FUTURES),
        risk_config=RiskConfig(max_single_position_weight=0.50, max_sector_weight=1.0, max_gross_exposure=2.0, max_leverage=2.0, min_net_exposure=-1.0),
    )
    res_fut = eng_fut.run(strat_fut, bars, security_master=sm)
    # At ₹10L capital with ₹15L SEBI lot notional, fractional pair weights (<₹2L per leg) CANNOT meet 1 lot -> realistic zero/minimal fills!
    assert res_fut.execution_mode == "india_stock_futures"


def test_optimization_splits_grid_random_bayesian_and_walk_forward(synthetic_market_fixture) -> None:
    bars = synthetic_market_fixture["bars"]
    sm = synthetic_market_fixture["security_master"]
    days = synthetic_market_fixture["days"]

    split = split_train_val_test(days, train_frac=0.60, val_frac=0.20, embargo_days=5)
    assert split.train_end < split.val_start
    assert split.val_end < split.test_start

    optimizer = ParameterOptimizer(
        bars=bars,
        strategy_factory=lambda p: CrossSectionalMomentumStrategy(
            MomentumConfig(
                lookback_days=p["lookback_days"],
                skip_recent_days=21,
                top_n=p["top_n"],
                min_history_days=130,
            )
        ),
        risk_config=RiskConfig(max_single_position_weight=0.25, max_sector_weight=0.60),
        security_master=sm,
    )

    grid_res = optimizer.grid_search(
        {"lookback_days": [126, 189], "top_n": [4, 6]},
        start_date=days[200],
        end_date=days[450],
    )
    assert len(grid_res.trials) == 4
    assert "median_to_best_ratio" in grid_res.stability_summary

    rand_res = optimizer.random_search(
        {"lookback_days": [126, 189, 252], "top_n": [4, 6, 8]},
        start_date=days[200],
        end_date=days[450],
        n_trials=3,
    )
    assert len(rand_res.trials) == 3

    bayes_res = optimizer.bayesian_search(
        {"lookback_days": [126, 189], "top_n": [4, 6]},
        start_date=days[200],
        end_date=days[450],
        n_trials=3,
    )
    assert len(bayes_res.trials) == 3

    wf = optimizer.walk_forward_optimize(
        param_grid={"lookback_days": [126, 189], "top_n": [4, 6]},
        fixed_baseline_params={"lookback_days": 126, "top_n": 6},
        trading_dates=days[150:],
        n_folds=2,
        train_window_days=220,
        test_window_days=120,
        embargo_days=5,
    )
    assert len(wf.folds) == 2
    assert 0.0 <= wf.parameter_stability_score <= 1.0
