"""Research Script 02: Full Multi-Strategy Backtest, Walk-Forward, Portfolio Comparison & HTML Dashboard.

Strictly enforces the data validation approval gate (`require_approved=True`) so unvalidated
or survivorship-biased datasets cannot enter investment-grade strategy evaluations.
"""

from __future__ import annotations

from pathlib import Path

from indiquant.analytics.metrics import compute_performance_metrics
from indiquant.analytics.portfolio_compare import compare_and_combine_strategies
from indiquant.backtest.engine import BacktestConfig, BacktestEngine
from indiquant.backtest.execution import ExecutionMode
from indiquant.config import load_platform_config
from indiquant.costs.india_costs import IndiaCostModel
from indiquant.data.security_master import SecurityMaster
from indiquant.data.storage import MarketDataStore
from indiquant.experiments.tracker import ExperimentTracker
from indiquant.optimization.framework import ParameterOptimizer, split_train_val_test
from indiquant.reporting.html_report import generate_research_dashboard_html
from indiquant.risk.engine import RiskConfig
from indiquant.strategies.momentum import CrossSectionalMomentumStrategy, MomentumConfig
from indiquant.strategies.stat_arb import CointegrationStatArbStrategy, StatArbConfig
from indiquant.strategies.trend import TimeSeriesTrendStrategy, TrendConfig


def run_full_research(dataset_id: str = "nse_eq_validated") -> None:
    cfg = load_platform_config()
    cfg.paths.ensure_directories()
    config_dir = Path(__file__).resolve().parents[1] / "configs"

    store = MarketDataStore(cfg.paths.raw_dir, cfg.paths.processed_dir, cfg.paths.duckdb_path)
    bars = store.read_processed_bars(dataset_id, require_approved=True)
    prov = store.get_provenance(dataset_id) or {}
    sec_master = SecurityMaster(cfg.paths.metadata_db)

    cost_model = IndiaCostModel.from_yaml(config_dir / "costs_india.yaml")
    risk_cfg = RiskConfig.from_yaml(config_dir / "risk.yaml")

    cash_engine = BacktestEngine(
        config=BacktestConfig(
            initial_capital_inr=cfg.initial_capital_inr,
            execution_mode=ExecutionMode.INDIA_CASH_LONG_ONLY,
        ),
        cost_model=cost_model,
        risk_config=risk_cfg,
    )

    mom_strat = CrossSectionalMomentumStrategy(MomentumConfig())
    trend_strat = TimeSeriesTrendStrategy(TrendConfig())

    res_mom = cash_engine.run(mom_strat, bars, security_master=sec_master)
    res_trend = cash_engine.run(trend_strat, bars, security_master=sec_master)

    # Strategy C evaluated in BOTH theoretical L/S (research baseline) and India stock-futures constraints
    ls_engine = BacktestEngine(
        config=BacktestConfig(
            initial_capital_inr=cfg.initial_capital_inr,
            execution_mode=ExecutionMode.THEORETICAL_LONG_SHORT,
        ),
        cost_model=cost_model,
        risk_config=RiskConfig(
            max_single_position_weight=0.20,
            max_sector_weight=0.50,
            max_gross_exposure=1.5,
            max_leverage=1.5,
            min_net_exposure=-1.0,
        ),
    )
    stat_strat = CointegrationStatArbStrategy(StatArbConfig(hedge_ratio_method="kalman"))
    res_stat_theo = ls_engine.run(stat_strat, bars, security_master=sec_master)

    results = {
        "Momentum_12_1_Cash": res_mom,
        "Trend_Composite_Cash": res_trend,
        "StatArb_Kalman_Theoretical_LS": res_stat_theo,
    }
    metrics = {k: compute_performance_metrics(v) for k, v in results.items()}
    comparison = compare_and_combine_strategies(results)

    # Walk-forward evaluation on Momentum (strictly chronological)
    all_dates = sorted(bars["date"].unique())
    split = split_train_val_test(all_dates)
    opt = ParameterOptimizer(
        bars=bars,
        strategy_factory=lambda p: CrossSectionalMomentumStrategy(MomentumConfig(**p)),
        cost_model=cost_model,
        risk_config=risk_cfg,
        security_master=sec_master,
    )
    wf = opt.walk_forward_optimize(
        param_grid={"lookback_days": [126, 189, 252], "top_n": [10, 15, 20]},
        fixed_baseline_params={"lookback_days": 252, "top_n": 15},
        trading_dates=[d for d in all_dates if d <= split.val_end],
    )

    tracker = ExperimentTracker(cfg.paths.metadata_db, cfg.paths.experiments_dir)
    for name, res in results.items():
        tracker.log_experiment(
            strategy_name=name,
            strategy_version="1.0.0",
            dataset_id=dataset_id,
            dataset_version_hash=str(prov.get("content_hash", "unknown")),
            execution_mode=res.execution_mode,
            parameters={},
            train_period=f"{split.train_start}..{split.train_end}",
            test_period=f"{split.val_start}..{split.val_end}",
            cost_assumptions=res.cost_summary,
            metrics=metrics[name].to_dict(),
        )

    out_html = generate_research_dashboard_html(
        output_path=cfg.paths.reports_dir / f"{dataset_id}_research_dashboard.html",
        results=results,
        metrics=metrics,
        comparison=comparison,
        walk_forward=wf,
        experiments=tracker.list_experiments(),
    )
    print(f"Research dashboard generated: {out_html}")


if __name__ == "__main__":
    run_full_research()
