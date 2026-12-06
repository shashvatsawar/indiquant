"""Portfolio-Level Multi-Strategy Comparison, Combination & Regime Analysis."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from indiquant.analytics.metrics import (
    PerformanceMetrics,
    compute_drawdown_series,
    compute_max_drawdown_duration,
    compute_performance_metrics,
)
from indiquant.backtest.engine import BacktestResult


@dataclass
class CombinedPortfolioComparison:
    standalone_metrics: dict[str, PerformanceMetrics]
    correlation_matrix: pd.DataFrame
    allocation_weights: dict[str, float]
    combined_unlevered_metrics: dict[str, float]
    combined_vol_targeted_metrics: dict[str, float]
    combined_equity_curve: pd.DataFrame
    diversification_ratio: float
    drawdown_reduction_pct: float
    regime_performance: dict[str, dict[str, float]] = field(default_factory=dict)


def _summarize_return_series(rets: pd.Series, rf_annual: float = 0.065) -> dict[str, float]:
    nav = (1.0 + rets).cumprod()
    n = len(rets)
    years = max(n / 252.0, 1.0 / 252.0)
    cagr = float(nav.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(rets.std(ddof=1) * np.sqrt(252.0)) if n > 1 else 0.0
    daily_rf = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    excess = rets - daily_rf
    sharpe = float((excess.mean() / rets.std(ddof=1)) * np.sqrt(252.0)) if vol > 1e-12 else 0.0
    max_dd = float(abs(compute_drawdown_series(nav).min()))
    dd_dur = compute_max_drawdown_duration(nav)
    calmar = float(cagr / max_dd) if max_dd > 1e-9 else 0.0
    return {
        "cagr": cagr,
        "annualized_volatility": vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "max_drawdown_duration_days": dd_dur,
        "calmar_ratio": calmar,
    }


def compare_and_combine_strategies(
    results: dict[str, BacktestResult],
    weights: dict[str, float] | None = None,
    target_annual_vol: float = 0.16,
    risk_free_rate_annual: float = 0.065,
    benchmark_series: pd.Series | None = None,
) -> CombinedPortfolioComparison:
    """Compare standalone strategies, cross-correlations, inverse-vol/custom blends, vol-targeting & regimes."""
    if not results:
        raise ValueError("At least one BacktestResult is required for comparison.")

    benchmarks = {"BENCHMARK": benchmark_series} if benchmark_series is not None else None
    standalone = {
        name: compute_performance_metrics(res, risk_free_rate_annual=risk_free_rate_annual, benchmarks=benchmarks)
        for name, res in results.items()
    }

    ret_df = pd.DataFrame({name: res.returns for name, res in results.items()}).fillna(0.0)
    corr_mat = ret_df.corr()

    # Default allocation: Risk-Parity (Inverse Volatility) normalized to 1.0
    if weights is None:
        vols = ret_df.std(ddof=1) * np.sqrt(252.0)
        inv_vols = {
            name: (1.0 / max(float(vols[name]), 0.05))
            for name in ret_df.columns
        }
        tot = sum(inv_vols.values())
        alloc = {k: v / tot for k, v in inv_vols.items()}
    else:
        tot = sum(abs(v) for v in weights.values()) or 1.0
        alloc = {k: v / tot for k, v in weights.items() if k in ret_df.columns}

    w_vec = np.array([alloc.get(c, 0.0) for c in ret_df.columns])
    comb_rets = pd.Series(ret_df.to_numpy() @ w_vec, index=ret_df.index, name="combined_unlevered")

    # Volatility-targeted combined portfolio (capped at 1.0x for cash realism, or up to 1.25x for research comparison)
    roll_vol = comb_rets.rolling(63, min_periods=20).std() * np.sqrt(252.0)
    vol_scalar = (target_annual_vol / roll_vol.replace(0.0, np.nan)).shift(1).clip(0.25, 1.0).fillna(1.0)
    comb_vt_rets = (comb_rets * vol_scalar).rename("combined_vol_targeted")

    unlev_metrics = _summarize_return_series(comb_rets, rf_annual=risk_free_rate_annual)
    vt_metrics = _summarize_return_series(comb_vt_rets, rf_annual=risk_free_rate_annual)

    # Diversification Ratio = weighted avg standalone vol / portfolio vol
    standalone_vols = np.array([max(float(ret_df[c].std(ddof=1) * np.sqrt(252.0)), 1e-6) for c in ret_df.columns])
    weighted_avg_vol = float(np.dot(np.abs(w_vec), standalone_vols))
    port_vol = max(unlev_metrics["annualized_volatility"], 1e-6)
    div_ratio = float(weighted_avg_vol / port_vol)

    weighted_avg_dd = float(
        sum(alloc[c] * standalone[c].max_drawdown for c in ret_df.columns)
    )
    dd_reduction_pct = (
        100.0 * (weighted_avg_dd - unlev_metrics["max_drawdown"]) / max(weighted_avg_dd, 1e-6)
    )

    eq_df = pd.DataFrame(
        {
            "combined_unlevered_nav": (1.0 + comb_rets).cumprod(),
            "combined_vol_targeted_nav": (1.0 + comb_vt_rets).cumprod(),
            **{f"{name}_nav": (1.0 + ret_df[name]).cumprod() for name in ret_df.columns},
        }
    )

    # Market regime analysis (Bull vs Bear / High-Vol vs Low-Vol on benchmark if available)
    regime_perf: dict[str, dict[str, float]] = {}
    if benchmark_series is not None:
        b_aligned = benchmark_series.reindex(ret_df.index).ffill()
        b_ma200 = b_aligned.rolling(200, min_periods=60).mean()
        b_rets = b_aligned.pct_change().fillna(0.0)
        b_vol = b_rets.rolling(63, min_periods=20).std() * np.sqrt(252.0)
        med_vol = float(b_vol.median()) if b_vol.notna().any() else 0.16

        regimes = {
            "BULL_REGIME": b_aligned >= b_ma200,
            "BEAR_REGIME": b_aligned < b_ma200,
            "LOW_VOL_REGIME": b_vol <= med_vol,
            "HIGH_VOL_REGIME": b_vol > med_vol,
        }
        for reg_name, mask in regimes.items():
            idx = mask[mask].index
            if len(idx) >= 20:
                regime_perf[reg_name] = {
                    "combined_ann_return": float(comb_rets.loc[idx].mean() * 252.0),
                    "combined_sharpe": float(
                        (comb_rets.loc[idx].mean() / max(comb_rets.loc[idx].std(), 1e-9)) * np.sqrt(252.0)
                    ),
                    **{
                        f"{name}_ann_return": float(ret_df.loc[idx, name].mean() * 252.0)
                        for name in ret_df.columns
                    },
                }

    return CombinedPortfolioComparison(
        standalone_metrics=standalone,
        correlation_matrix=corr_mat,
        allocation_weights=alloc,
        combined_unlevered_metrics=unlev_metrics,
        combined_vol_targeted_metrics=vt_metrics,
        combined_equity_curve=eq_df,
        diversification_ratio=div_ratio,
        drawdown_reduction_pct=dd_reduction_pct,
        regime_performance=regime_perf,
    )
