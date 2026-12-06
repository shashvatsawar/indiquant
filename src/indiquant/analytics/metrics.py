"""Comprehensive Quantitative Performance Evaluation & Benchmark Analytics.

Computes all required metrics:
- Gross and Net CAGR
- Annual returns & Monthly returns matrix
- Sharpe ratio, Sortino ratio, Calmar ratio
- Maximum drawdown & Maximum drawdown duration (trading days)
- Annualized volatility
- Win rate & Profit factor
- Annualized turnover & Total transaction costs (% of initial & final capital)
- Average gross/net exposure
- Worst rolling 12-month (252-day) return
- Percentage of profitable calendar years
- Benchmark comparison vs Nifty 50 TRI, Nifty 500 TRI, and Cash / T-Bill rate
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from indiquant.backtest.engine import BacktestResult


@dataclass
class PerformanceMetrics:
    strategy_name: str
    execution_mode: str
    result_type: str  # Explicitly labeled: "HISTORICAL_BACKTEST" vs "PAPER_TRADING"
    start_date: str
    end_date: str
    trading_days: int
    years: float
    net_cagr: float
    gross_cagr: float
    total_return_net: float
    total_return_gross: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    calmar_ratio: float
    win_rate: float
    profit_factor: float
    annualized_turnover: float
    total_transaction_costs_inr: float
    cost_drag_annual_pct: float
    avg_gross_exposure: float
    avg_net_exposure: float
    worst_rolling_12m_return: float
    pct_profitable_years: float
    annual_returns: dict[int, float] = field(default_factory=dict)
    benchmark_comparisons: dict[str, dict[str, float]] = field(default_factory=dict)
    meets_15pct_hurdle: bool = False
    meets_20pct_target: bool = False
    within_drawdown_tolerance: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_drawdown_series(nav: pd.Series) -> pd.Series:
    running_max = nav.cummax()
    return (nav / running_max) - 1.0


def compute_max_drawdown_duration(nav: pd.Series) -> int:
    running_max = nav.cummax()
    underwater = nav < running_max
    max_dur = 0
    cur_dur = 0
    for is_uw in underwater:
        if is_uw:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0
    return int(max_dur)


def compute_monthly_returns_table(returns: pd.Series) -> pd.DataFrame:
    """Return Year x Month (1..12) compounded monthly return matrix."""
    s = returns.copy()
    s.index = pd.to_datetime(s.index)
    monthly = (1.0 + s).resample("ME").prod() - 1.0
    tbl = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "ret": monthly.values})
    piv = tbl.pivot(index="year", columns="month", values="ret")
    return piv


def compute_performance_metrics(
    result: BacktestResult,
    risk_free_rate_annual: float = 0.065,
    benchmarks: dict[str, pd.Series] | None = None,
    result_type: str = "HISTORICAL_BACKTEST",
) -> PerformanceMetrics:
    """Calculate full performance analytics suite from a BacktestResult."""
    eq = result.equity_curve
    net_nav = eq["nav"].astype(float)
    gross_nav = eq["gross_nav"].astype(float)
    net_rets = result.returns.astype(float)

    n_days = len(net_nav)
    years = max(n_days / 252.0, 1.0 / 252.0)

    total_ret_net = (net_nav.iloc[-1] / result.initial_capital_inr) - 1.0
    total_ret_gross = (gross_nav.iloc[-1] / result.initial_capital_inr) - 1.0

    net_cagr = float((max(net_nav.iloc[-1], 1e-6) / result.initial_capital_inr) ** (1.0 / years) - 1.0)
    gross_cagr = float((max(gross_nav.iloc[-1], 1e-6) / result.initial_capital_inr) ** (1.0 / years) - 1.0)

    ann_vol = float(net_rets.std(ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    daily_rf = (1.0 + risk_free_rate_annual) ** (1.0 / 252.0) - 1.0
    excess = net_rets - daily_rf

    sharpe = float((excess.mean() / net_rets.std(ddof=1)) * np.sqrt(252.0)) if ann_vol > 1e-12 else 0.0
    downside = excess[excess < 0.0]
    downside_std = float(np.sqrt((downside**2).mean()) * np.sqrt(252.0)) if len(downside) > 0 else 0.0
    sortino = float((excess.mean() * 252.0) / downside_std) if downside_std > 1e-12 else 0.0

    dd_series = compute_drawdown_series(net_nav)
    max_dd = float(abs(dd_series.min()))
    max_dd_dur = compute_max_drawdown_duration(net_nav)
    calmar = float(net_cagr / max_dd) if max_dd > 1e-9 else 0.0

    # Trade-level win rate & profit factor (fallback to daily return stats if no closed trades)
    pnls = result.closed_trade_pnls
    if pnls:
        wins = [p for p in pnls if p > 0]
        losses = [abs(p) for p in pnls if p < 0]
        win_rate = len(wins) / len(pnls)
        profit_factor = (sum(wins) / sum(losses)) if sum(losses) > 0 else float("inf") if sum(wins) > 0 else 0.0
    else:
        pos_days = net_rets[net_rets > 0]
        neg_days = net_rets[net_rets < 0].abs()
        nonzero = len(pos_days) + len(neg_days)
        win_rate = float(len(pos_days) / nonzero) if nonzero > 0 else 0.0
        profit_factor = float(pos_days.sum() / neg_days.sum()) if neg_days.sum() > 0 else 0.0

    # Turnover & costs
    avg_nav = float(net_nav.mean()) if len(net_nav) > 0 else result.initial_capital_inr
    total_turnover = float(eq["daily_turnover_inr"].sum())
    ann_turnover = float((total_turnover / max(avg_nav, 1.0)) / years)
    total_costs = float(result.cost_summary.get("total_costs_inr", eq["daily_cost_inr"].sum()))
    cost_drag_annual = float(gross_cagr - net_cagr)

    avg_gross_exp = float(eq["gross_exposure"].mean())
    avg_net_exp = float(eq["net_exposure"].mean())

    # Worst rolling 12-month (252 trading days) return
    if len(net_nav) >= 252:
        roll_12m = net_nav.pct_change(periods=252).dropna()
        worst_12m = float(roll_12m.min()) if not roll_12m.empty else float(total_ret_net)
    else:
        worst_12m = float(total_ret_net)

    # Annual returns & % profitable calendar years
    dt_rets = net_rets.copy()
    dt_rets.index = pd.to_datetime(dt_rets.index)
    ann_series = (1.0 + dt_rets).resample("YE").prod() - 1.0
    annual_returns = {int(ts.year): float(val) for ts, val in ann_series.items()}
    pct_prof_years = (
        100.0 * sum(1 for v in annual_returns.values() if v > 0) / len(annual_returns)
        if annual_returns
        else 0.0
    )

    # Benchmark comparisons (Nifty 50 TRI, Nifty 500 TRI, Cash/T-Bill)
    bench_comps: dict[str, dict[str, float]] = {
        "CASH_TBILL": {
            "benchmark_cagr": risk_free_rate_annual,
            "excess_cagr": net_cagr - risk_free_rate_annual,
        }
    }
    for b_name, b_series in (benchmarks or {}).items():
        b_aligned = b_series.reindex(net_nav.index).dropna()
        if len(b_aligned) < 2:
            continue
        b_rets = b_aligned.pct_change().dropna()
        common_idx = net_rets.index.intersection(b_rets.index)
        if len(common_idx) < 5:
            continue
        b_years = max(len(b_aligned) / 252.0, 1.0 / 252.0)
        b_cagr = float((b_aligned.iloc[-1] / b_aligned.iloc[0]) ** (1.0 / b_years) - 1.0)
        b_dd = float(abs(compute_drawdown_series(b_aligned).min()))
        s_r = net_rets.loc[common_idx]
        b_r = b_rets.loc[common_idx]
        cov = np.cov(s_r, b_r)
        beta = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 1e-12 else 0.0
        active = s_r - b_r
        te = float(active.std(ddof=1) * np.sqrt(252.0))
        info_ratio = float((active.mean() * 252.0) / te) if te > 1e-12 else 0.0
        bench_comps[b_name] = {
            "benchmark_cagr": b_cagr,
            "benchmark_max_drawdown": b_dd,
            "excess_cagr": net_cagr - b_cagr,
            "beta": beta,
            "information_ratio": info_ratio,
        }

    return PerformanceMetrics(
        strategy_name=result.strategy_name,
        execution_mode=result.execution_mode,
        result_type=result_type,
        start_date=result.start_date.isoformat(),
        end_date=result.end_date.isoformat(),
        trading_days=n_days,
        years=round(years, 3),
        net_cagr=net_cagr,
        gross_cagr=gross_cagr,
        total_return_net=float(total_ret_net),
        total_return_gross=float(total_ret_gross),
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        max_drawdown_duration_days=max_dd_dur,
        calmar_ratio=calmar,
        win_rate=float(win_rate),
        profit_factor=float(profit_factor) if np.isfinite(profit_factor) else 999.0,
        annualized_turnover=ann_turnover,
        total_transaction_costs_inr=total_costs,
        cost_drag_annual_pct=cost_drag_annual,
        avg_gross_exposure=avg_gross_exp,
        avg_net_exposure=avg_net_exp,
        worst_rolling_12m_return=worst_12m,
        pct_profitable_years=pct_prof_years,
        annual_returns=annual_returns,
        benchmark_comparisons=bench_comps,
        meets_15pct_hurdle=net_cagr >= 0.15,
        meets_20pct_target=net_cagr >= 0.20,
        within_drawdown_tolerance=max_dd <= 0.40,
    )
