"""Scientifically Rigorous Parameter Optimization & Walk-Forward Validation Framework.

Supports:
- Strict chronological Train / Validation / Untouched Holdout Test split (with embargo gap)
- Grid Search
- Random Search
- Bayesian Optimization (Optuna TPE)
- Walk-Forward Optimization (compares Adaptive OOS vs Fixed Baseline OOS!)
- Purged Time-Series Cross-Validation (prevents serial-correlation leakage)
- Parameter Stability Analysis (evaluates neighborhood Sharpe plateau vs isolated peak)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from itertools import product
from typing import Any

import numpy as np
import optuna
import pandas as pd

from indiquant.analytics.metrics import compute_performance_metrics
from indiquant.backtest.engine import BacktestConfig, BacktestEngine
from indiquant.costs.india_costs import IndiaCostModel
from indiquant.data.security_master import SecurityMaster
from indiquant.risk.engine import RiskConfig

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class ChronologicalSplit:
    train_start: date
    train_end: date
    val_start: date
    val_end: date
    test_start: date
    test_end: date
    embargo_days: int


def split_train_val_test(
    trading_dates: list[date],
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    embargo_days: int = 5,
) -> ChronologicalSplit:
    """Split trading dates chronologically with an embargo buffer between splits to prevent leakage."""
    dates = sorted(trading_dates)
    n = len(dates)
    if n < 60:
        raise ValueError("Need at least 60 trading dates for train/val/test split.")
    train_end_idx = int(n * train_frac)
    val_start_idx = min(train_end_idx + embargo_days, n - 20)
    val_end_idx = min(int(n * (train_frac + val_frac)), n - 10)
    test_start_idx = min(val_end_idx + embargo_days, n - 1)
    return ChronologicalSplit(
        train_start=dates[0],
        train_end=dates[train_end_idx - 1],
        val_start=dates[val_start_idx],
        val_end=dates[val_end_idx - 1],
        test_start=dates[test_start_idx],
        test_end=dates[-1],
        embargo_days=embargo_days,
    )


@dataclass
class TrialRecord:
    params: dict[str, Any]
    objective_score: float
    sharpe: float
    net_cagr: float
    max_drawdown: float
    calmar: float


@dataclass
class OptimizationResult:
    method: str
    best_params: dict[str, Any]
    best_score: float
    trials: list[TrialRecord]
    stability_summary: dict[str, float] = field(default_factory=dict)


@dataclass
class WalkForwardFoldResult:
    fold_index: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    selected_params: dict[str, Any]
    in_sample_sharpe: float
    oos_adaptive_sharpe: float
    oos_adaptive_cagr: float
    oos_fixed_sharpe: float
    oos_fixed_cagr: float


@dataclass
class WalkForwardReport:
    folds: list[WalkForwardFoldResult]
    mean_oos_adaptive_sharpe: float
    mean_oos_fixed_sharpe: float
    adaptive_beats_fixed: bool
    parameter_stability_score: float


def composite_risk_adjusted_objective(metrics_dict: dict[str, float]) -> float:
    """Penalized risk-adjusted objective (NEVER optimize solely for CAGR!)."""
    sharpe = float(metrics_dict.get("sharpe_ratio", 0.0))
    calmar = float(metrics_dict.get("calmar_ratio", 0.0))
    max_dd = float(metrics_dict.get("max_drawdown", 1.0))
    turnover = float(metrics_dict.get("annualized_turnover", 0.0))
    dd_penalty = max(0.0, max_dd - 0.30) * 3.0
    turnover_penalty = max(0.0, turnover - 6.0) * 0.05
    return float(0.65 * sharpe + 0.35 * min(calmar, 3.0) - dd_penalty - turnover_penalty)


class ParameterOptimizer:
    """Grid, Random, Bayesian, Purged CV, Walk-Forward & Parameter Stability Optimizer."""

    def __init__(
        self,
        bars: pd.DataFrame,
        strategy_factory: Callable[[dict[str, Any]], Any],
        backtest_config: BacktestConfig | None = None,
        cost_model: IndiaCostModel | None = None,
        risk_config: RiskConfig | None = None,
        security_master: SecurityMaster | None = None,
        benchmark_series: pd.Series | None = None,
    ) -> None:
        self.bars = bars
        self.strategy_factory = strategy_factory
        self.backtest_config = backtest_config or BacktestConfig()
        self.cost_model = cost_model or IndiaCostModel()
        self.risk_config = risk_config or RiskConfig()
        self.security_master = security_master
        self.benchmark_series = benchmark_series

    def _evaluate_once(
        self,
        params: dict[str, Any],
        start_date: date,
        end_date: date,
    ) -> TrialRecord:
        engine = BacktestEngine(
            config=self.backtest_config,
            cost_model=self.cost_model,
            risk_config=self.risk_config,
        )
        strat = self.strategy_factory(params)
        # Note: Engine receives bars up to end_date (warm-up before start_date allowed for indicators,
        # NEVER future data past end_date!)
        bars_masked = self.bars[pd.to_datetime(self.bars["date"]).dt.date <= end_date]
        res = engine.run(
            strategy=strat,
            bars=bars_masked,
            security_master=self.security_master,
            start_date=start_date,
            end_date=end_date,
            benchmark_series=self.benchmark_series,
        )
        m = compute_performance_metrics(res)
        score = composite_risk_adjusted_objective(m.to_dict())
        return TrialRecord(
            params=dict(params),
            objective_score=score,
            sharpe=m.sharpe_ratio,
            net_cagr=m.net_cagr,
            max_drawdown=m.max_drawdown,
            calmar=m.calmar_ratio,
        )

    def _compute_stability(self, trials: list[TrialRecord]) -> dict[str, float]:
        if not trials:
            return {"mean_score": 0.0, "std_score": 0.0, "top_quartile_ratio": 0.0, "pct_positive_sharpe": 0.0}
        scores = np.array([t.objective_score for t in trials], dtype=float)
        sharpes = np.array([t.sharpe for t in trials], dtype=float)
        best = float(np.max(scores))
        med = float(np.median(scores))
        return {
            "best_score": best,
            "median_score": med,
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "median_to_best_ratio": float(med / best) if best > 1e-6 else 0.0,
            "pct_positive_sharpe": float(100.0 * np.mean(sharpes > 0)),
        }

    def grid_search(
        self,
        param_grid: dict[str, list[Any]],
        start_date: date,
        end_date: date,
    ) -> OptimizationResult:
        keys = list(param_grid.keys())
        combos = [dict(zip(keys, vals, strict=True)) for vals in product(*param_grid.values())]
        trials = [self._evaluate_once(p, start_date, end_date) for p in combos]
        best = max(trials, key=lambda t: t.objective_score)
        return OptimizationResult(
            method="grid_search",
            best_params=best.params,
            best_score=best.objective_score,
            trials=trials,
            stability_summary=self._compute_stability(trials),
        )

    def random_search(
        self,
        param_space: dict[str, list[Any]],
        start_date: date,
        end_date: date,
        n_trials: int = 12,
        seed: int = 42,
    ) -> OptimizationResult:
        rng = np.random.default_rng(seed)
        keys = list(param_space.keys())
        trials: list[TrialRecord] = []
        seen: set[tuple[Any, ...]] = set()
        for _ in range(n_trials * 3):
            if len(trials) >= n_trials:
                break
            params = {k: param_space[k][int(rng.integers(0, len(param_space[k])))] for k in keys}
            sig = tuple(params[k] for k in keys)
            if sig in seen:
                continue
            seen.add(sig)
            trials.append(self._evaluate_once(params, start_date, end_date))
        best = max(trials, key=lambda t: t.objective_score)
        return OptimizationResult(
            method="random_search",
            best_params=best.params,
            best_score=best.objective_score,
            trials=trials,
            stability_summary=self._compute_stability(trials),
        )

    def bayesian_search(
        self,
        param_space: dict[str, list[Any]],
        start_date: date,
        end_date: date,
        n_trials: int = 12,
        seed: int = 42,
    ) -> OptimizationResult:
        """Bayesian TPE optimization via Optuna over discrete or continuous search spaces."""
        trials: list[TrialRecord] = []

        def objective(trial: optuna.Trial) -> float:
            params: dict[str, Any] = {}
            for k, choices in param_space.items():
                params[k] = trial.suggest_categorical(k, choices)
            rec = self._evaluate_once(params, start_date, end_date)
            trials.append(rec)
            return rec.objective_score

        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best = max(trials, key=lambda t: t.objective_score)
        return OptimizationResult(
            method="bayesian_optuna_tpe",
            best_params=best.params,
            best_score=best.objective_score,
            trials=trials,
            stability_summary=self._compute_stability(trials),
        )

    def purged_time_series_cv(
        self,
        params: dict[str, Any],
        trading_dates: list[date],
        n_splits: int = 3,
        embargo_days: int = 10,
    ) -> dict[str, float]:
        """Evaluate fixed params across expanding purged time-series cross-validation folds."""
        dates = sorted(trading_dates)
        fold_size = len(dates) // (n_splits + 1)
        sharpes: list[float] = []
        cagrs: list[float] = []
        for i in range(1, n_splits + 1):
            val_start_idx = min(i * fold_size + embargo_days, len(dates) - 20)
            val_end_idx = min((i + 1) * fold_size, len(dates)) - 1
            if val_end_idx <= val_start_idx + 15:
                continue
            rec = self._evaluate_once(params, dates[val_start_idx], dates[val_end_idx])
            sharpes.append(rec.sharpe)
            cagrs.append(rec.net_cagr)
        return {
            "n_folds": len(sharpes),
            "mean_cv_sharpe": float(np.mean(sharpes)) if sharpes else 0.0,
            "std_cv_sharpe": float(np.std(sharpes)) if sharpes else 0.0,
            "mean_cv_cagr": float(np.mean(cagrs)) if cagrs else 0.0,
        }

    def walk_forward_optimize(
        self,
        param_grid: dict[str, list[Any]],
        fixed_baseline_params: dict[str, Any],
        trading_dates: list[date],
        n_folds: int = 3,
        train_window_days: int = 252,
        test_window_days: int = 126,
        embargo_days: int = 5,
    ) -> WalkForwardReport:
        """Walk-forward optimization explicitly benchmarked against fixed baseline parameters OOS."""
        dates = sorted(trading_dates)
        folds: list[WalkForwardFoldResult] = []
        chosen_param_sets: list[tuple[tuple[str, Any], ...]] = []

        for f in range(n_folds):
            tr_start_idx = f * test_window_days
            tr_end_idx = tr_start_idx + train_window_days - 1
            te_start_idx = tr_end_idx + embargo_days + 1
            te_end_idx = min(te_start_idx + test_window_days - 1, len(dates) - 1)
            if te_start_idx >= len(dates) - 20 or tr_end_idx >= len(dates):
                break

            tr_start, tr_end = dates[tr_start_idx], dates[tr_end_idx]
            te_start, te_end = dates[te_start_idx], dates[te_end_idx]

            opt = self.grid_search(param_grid, tr_start, tr_end)
            best_is = max(opt.trials, key=lambda t: t.objective_score)
            oos_adaptive = self._evaluate_once(opt.best_params, te_start, te_end)
            oos_fixed = self._evaluate_once(fixed_baseline_params, te_start, te_end)

            chosen_param_sets.append(tuple(sorted(opt.best_params.items())))
            folds.append(
                WalkForwardFoldResult(
                    fold_index=f + 1,
                    train_start=tr_start,
                    train_end=tr_end,
                    test_start=te_start,
                    test_end=te_end,
                    selected_params=opt.best_params,
                    in_sample_sharpe=best_is.sharpe,
                    oos_adaptive_sharpe=oos_adaptive.sharpe,
                    oos_adaptive_cagr=oos_adaptive.net_cagr,
                    oos_fixed_sharpe=oos_fixed.sharpe,
                    oos_fixed_cagr=oos_fixed.net_cagr,
                )
            )

        mean_adapt = float(np.mean([x.oos_adaptive_sharpe for x in folds])) if folds else 0.0
        mean_fixed = float(np.mean([x.oos_fixed_sharpe for x in folds])) if folds else 0.0
        # Stability = fraction of folds selecting the modal parameter set
        if chosen_param_sets:
            from collections import Counter
            top_freq = Counter(chosen_param_sets).most_common(1)[0][1]
            param_stab = float(top_freq / len(chosen_param_sets))
        else:
            param_stab = 0.0

        return WalkForwardReport(
            folds=folds,
            mean_oos_adaptive_sharpe=mean_adapt,
            mean_oos_fixed_sharpe=mean_fixed,
            adaptive_beats_fixed=mean_adapt > mean_fixed,
            parameter_stability_score=param_stab,
        )
