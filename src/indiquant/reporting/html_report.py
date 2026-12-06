"""Standalone Interactive Plotly HTML Research & Data Quality Dashboard Generator.

Displays:
- Portfolio equity curves & Strategy comparisons
- Underwater drawdown charts
- Monthly return heatmaps
- Rolling 63-day Sharpe ratio & rolling volatility
- Latest portfolio holdings & Transaction cost breakdown (STT, stamp duty, brokerage, DP, slippage)
- Data quality audit dashboard & validation gate status
- Experiment history & Out-of-sample walk-forward results
- Clear separation between verified observations and assumptions/simulations
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from indiquant.analytics.metrics import (
    PerformanceMetrics,
    compute_drawdown_series,
    compute_monthly_returns_table,
)
from indiquant.analytics.portfolio_compare import CombinedPortfolioComparison
from indiquant.backtest.engine import BacktestResult
from indiquant.data.validation import DataQualityReport
from indiquant.experiments.tracker import ExperimentRecord
from indiquant.optimization.framework import WalkForwardReport


def _fig_to_div(fig: go.Figure, include_js: bool = False) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn" if include_js else False,
        config={"responsive": True},
    )


def generate_research_dashboard_html(
    output_path: Path,
    results: dict[str, BacktestResult],
    metrics: dict[str, PerformanceMetrics],
    comparison: CombinedPortfolioComparison | None = None,
    quality_report: DataQualityReport | None = None,
    walk_forward: WalkForwardReport | None = None,
    experiments: list[ExperimentRecord] | None = None,
    benchmark_series: pd.Series | None = None,
    title: str = "IndiQuant — Indian Equity Quantitative Research Dashboard",
) -> Path:
    """Render a complete, self-contained interactive HTML research dashboard."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Equity Curve Comparison Chart (Normalized to ₹10,00,000)
    eq_fig = go.Figure()
    for name, res in results.items():
        nav = res.equity_curve["nav"]
        eq_fig.add_trace(
            go.Scatter(x=list(nav.index), y=nav.values, mode="lines", name=f"{name} (Net)")
        )
    if comparison is not None:
        comb_nav = comparison.combined_equity_curve["combined_unlevered_nav"] * 1_000_000.0
        eq_fig.add_trace(
            go.Scatter(
                x=list(comb_nav.index),
                y=comb_nav.values,
                mode="lines",
                name="Combined Multi-Strategy (Unlevered)",
                line={"width": 3, "dash": "solid"},
            )
        )
    if benchmark_series is not None and not benchmark_series.empty:
        first_res = next(iter(results.values()))
        b_aligned = benchmark_series.reindex(first_res.equity_curve.index).ffill().bfill()
        b_norm = 1_000_000.0 * (b_aligned / max(float(b_aligned.iloc[0]), 1e-6))
        eq_fig.add_trace(
            go.Scatter(
                x=list(b_norm.index),
                y=b_norm.values,
                mode="lines",
                name="Benchmark (Nifty TRI Proxy)",
                line={"dash": "dot", "color": "#888888"},
            )
        )
    eq_fig.update_layout(
        title="Portfolio Equity Curves (₹ INR, Net of Indian Statutory Costs & Slippage)",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (₹)",
        template="plotly_white",
        height=420,
    )

    # 2. Drawdown Comparison Chart
    dd_fig = go.Figure()
    for name, res in results.items():
        dd = compute_drawdown_series(res.equity_curve["nav"]) * 100.0
        dd_fig.add_trace(
            go.Scatter(x=list(dd.index), y=dd.values, mode="lines", name=name, fill="tozeroy")
        )
    dd_fig.update_layout(
        title="Underwater Drawdown Curves (%)",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template="plotly_white",
        height=340,
    )

    # 3. Rolling 63-day Sharpe & Volatility (Primary Strategy)
    primary_name = next(iter(results.keys()))
    primary_res = results[primary_name]
    p_rets = primary_res.returns
    roll_vol = (p_rets.rolling(63, min_periods=20).std() * np.sqrt(252.0) * 100.0).dropna()
    roll_sharpe = (
        (p_rets.rolling(63, min_periods=20).mean() / p_rets.rolling(63, min_periods=20).std().replace(0.0, np.nan))
        * np.sqrt(252.0)
    ).dropna()

    roll_fig = go.Figure()
    roll_fig.add_trace(go.Scatter(x=list(roll_sharpe.index), y=roll_sharpe.values, name="Rolling 63d Sharpe"))
    roll_fig.add_trace(
        go.Scatter(x=list(roll_vol.index), y=roll_vol.values, name="Rolling 63d Ann Vol (%)", yaxis="y2")
    )
    roll_fig.update_layout(
        title=f"Rolling 63-Day Sharpe & Annualized Volatility — {primary_name}",
        yaxis={"title": "Sharpe Ratio"},
        yaxis2={"title": "Annualized Volatility (%)", "overlaying": "y", "side": "right"},
        template="plotly_white",
        height=340,
    )

    # 4. Monthly Returns Heatmap (Primary Strategy)
    monthly_tbl = compute_monthly_returns_table(p_rets) * 100.0
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    z_vals = []
    for yr in monthly_tbl.index:
        row_vals = [
            round(float(monthly_tbl.loc[yr, m]), 2) if (m in monthly_tbl.columns and pd.notna(monthly_tbl.loc[yr, m])) else None
            for m in range(1, 13)
        ]
        z_vals.append(row_vals)
    hm_fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=month_labels,
            y=[str(y) for y in monthly_tbl.index],
            colorscale="RdYlGn",
            zmid=0,
            text=[[f"{v:.1f}%" if v is not None else "" for v in r] for r in z_vals],
            texttemplate="%{text}",
        )
    )
    hm_fig.update_layout(title=f"Monthly Net Return Heatmap (%) — {primary_name}", template="plotly_white", height=320)

    # 5. Transaction Cost Breakdown Bar Chart
    cost_fig = go.Figure()
    for name, res in results.items():
        cs = res.cost_summary
        cats = ["STT", "Stamp Duty", "NSE/SEBI/GST", "DP Charges", "Brokerage", "Slippage", "Carry/Rollover"]
        vals = [
            cs.get("stt_inr", 0.0),
            cs.get("stamp_duty_inr", 0.0),
            cs.get("exchange_sebi_gst_inr", 0.0),
            cs.get("dp_charges_inr", 0.0),
            cs.get("brokerage_inr", 0.0),
            cs.get("slippage_inr", 0.0),
            cs.get("carry_rollover_inr", 0.0),
        ]
        cost_fig.add_trace(go.Bar(name=name, x=cats, y=vals))
    cost_fig.update_layout(
        title="Cumulative Indian Transaction Cost Breakdown (₹ INR)",
        barmode="group",
        yaxis_title="Cost (₹)",
        template="plotly_white",
        height=340,
    )

    # Build HTML tables
    metric_rows = []
    for name, m in metrics.items():
        metric_rows.append(
            f"<tr><td><b>{name}</b></td><td>{m.execution_mode}</td>"
            f"<td>{m.gross_cagr:.2%}</td><td><b>{m.net_cagr:.2%}</b></td>"
            f"<td>{m.sharpe_ratio:.2f}</td><td>{m.sortino_ratio:.2f}</td>"
            f"<td>{m.max_drawdown:.2%}</td><td>{m.max_drawdown_duration_days}d</td>"
            f"<td>{m.calmar_ratio:.2f}</td><td>{m.annualized_volatility:.2%}</td>"
            f"<td>{m.annualized_turnover:.2f}x</td><td>₹{m.total_transaction_costs_inr:,.0f}</td>"
            f"<td>{m.worst_rolling_12m_return:.2%}</td><td>{m.pct_profitable_years:.0f}%</td></tr>"
        )

    # Latest holdings table
    holdings_html = "<p>No open holdings at end of simulation.</p>"
    if primary_res.holdings_history:
        last_h = primary_res.holdings_history[-1]
        h_rows = []
        for sid, info in sorted(last_h["holdings"].items(), key=lambda kv: abs(kv[1]["weight"]), reverse=True):
            h_rows.append(
                f"<tr><td>{sid}</td><td>{info['qty']}</td><td>₹{info['price']:,.2f}</td>"
                f"<td>₹{info['value']:,.0f}</td><td>{info['weight']:.2%}</td></tr>"
            )
        holdings_html = (
            f"<p>Latest Holdings Snapshot ({primary_name}, as of {last_h['date']}):</p>"
            "<table><thead><tr><th>Security</th><th>Qty</th><th>Price</th><th>Market Value</th><th>Weight</th></tr></thead>"
            f"<tbody>{''.join(h_rows)}</tbody></table>"
        )

    # Data quality section
    dq_html = "<p>No data quality report attached.</p>"
    if quality_report is not None:
        badge = "APPROVED" if quality_report.approved_for_investment_grade else "REJECTED"
        dq_rows = "".join(
            f"<tr><td>{c.check_name}</td><td>{c.severity}</td><td>{'PASS' if c.passed else 'FAIL'}</td>"
            f"<td>{c.issue_count}</td><td>{c.details}</td></tr>"
            for c in quality_report.checks
        )
        dq_html = (
            f"<p><b>Dataset:</b> {quality_report.dataset_id} | <b>Source:</b> {quality_report.source_provider} | "
            f"<b>Coverage:</b> {quality_report.coverage_pct:.2f}% | <b>Gate:</b> <b>{badge}</b></p>"
            "<table><thead><tr><th>Check</th><th>Severity</th><th>Status</th><th>Issues</th><th>Details</th></tr></thead>"
            f"<tbody>{dq_rows}</tbody></table>"
        )

    # Walk-forward section
    wf_html = "<p>Walk-forward optimization not included in this report.</p>"
    if walk_forward is not None:
        wf_rows = "".join(
            f"<tr><td>{f.fold_index}</td><td>{f.train_start} → {f.train_end}</td>"
            f"<td>{f.test_start} → {f.test_end}</td><td><code>{f.selected_params}</code></td>"
            f"<td>{f.in_sample_sharpe:.2f}</td><td>{f.oos_adaptive_sharpe:.2f}</td>"
            f"<td>{f.oos_fixed_sharpe:.2f}</td><td>{f.oos_adaptive_cagr:.2%}</td></tr>"
            for f in walk_forward.folds
        )
        wf_html = (
            f"<p><b>Mean OOS Adaptive Sharpe:</b> {walk_forward.mean_oos_adaptive_sharpe:.2f} | "
            f"<b>Mean OOS Fixed Baseline Sharpe:</b> {walk_forward.mean_oos_fixed_sharpe:.2f} | "
            f"<b>Adaptive Beats Fixed:</b> {walk_forward.adaptive_beats_fixed} | "
            f"<b>Parameter Stability:</b> {walk_forward.parameter_stability_score:.0%}</p>"
            "<table><thead><tr><th>Fold</th><th>Train</th><th>OOS Test</th><th>Selected Params</th>"
            "<th>IS Sharpe</th><th>OOS Adaptive Sharpe</th><th>OOS Fixed Sharpe</th><th>OOS CAGR</th></tr></thead>"
            f"<tbody>{wf_rows}</tbody></table>"
        )

    # Experiment history section
    exp_html = "<p>No experiments logged yet.</p>"
    if experiments:
        e_rows = "".join(
            f"<tr><td>{e.experiment_id}</td><td>{e.strategy_name} v{e.strategy_version}</td>"
            f"<td>{e.dataset_id} ({e.dataset_version_hash[:8]})</td><td>{e.execution_mode}</td>"
            f"<td>{e.test_period}</td><td>{e.code_commit}</td>"
            f"<td>{e.metrics.get('net_cagr', 0.0):.2%}</td><td>{e.metrics.get('sharpe_ratio', 0.0):.2f}</td></tr>"
            for e in experiments[:20]
        )
        exp_html = (
            "<table><thead><tr><th>ID</th><th>Strategy</th><th>Dataset (Hash)</th><th>Exec Mode</th>"
            "<th>Period</th><th>Commit</th><th>Net CAGR</th><th>Sharpe</th></tr></thead>"
            f"<tbody>{e_rows}</tbody></table>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 24px 36px; color: #1f2937; background: #f9fafb; }}
    h1, h2 {{ color: #111827; }}
    .banner {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 12px 16px; margin-bottom: 20px; border-radius: 4px; }}
    .card {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; margin-bottom: 22px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 7px 10px; text-align: left; }}
    th {{ background: #f3f4f6; font-weight: 600; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <div class="banner">
    <b>Scientific Disclosure:</b> Results displayed below are <b>HISTORICAL BACKTEST SIMULATIONS</b> using documented cost, slippage, and liquidity assumptions — NOT live trading returns. Target hurdles (15%–20% net CAGR) are research objectives, not guarantees.
  </div>

  <div class="card">
    <h2>1. Strategy Performance Comparison (Net of Indian Statutory Costs &amp; Slippage)</h2>
    <table>
      <thead>
        <tr>
          <th>Strategy</th><th>Exec Mode</th><th>Gross CAGR</th><th>Net CAGR</th>
          <th>Sharpe</th><th>Sortino</th><th>Max DD</th><th>DD Dur</th>
          <th>Calmar</th><th>Ann Vol</th><th>Turnover</th><th>Total Costs</th>
          <th>Worst 12M</th><th>% Prof Yrs</th>
        </tr>
      </thead>
      <tbody>{''.join(metric_rows)}</tbody>
    </table>
  </div>

  <div class="card">{_fig_to_div(eq_fig, include_js=True)}</div>
  <div class="card">{_fig_to_div(dd_fig)}</div>
  <div class="card">{_fig_to_div(roll_fig)}</div>
  <div class="card">{_fig_to_div(hm_fig)}</div>
  <div class="card">{_fig_to_div(cost_fig)}</div>

  <div class="card"><h2>2. Latest Portfolio Holdings</h2>{holdings_html}</div>
  <div class="card"><h2>3. Data Quality &amp; Validation Audit</h2>{dq_html}</div>
  <div class="card"><h2>4. Out-of-Sample Walk-Forward Evaluation</h2>{wf_html}</div>
  <div class="card"><h2>5. Reproducible Experiment Registry</h2>{exp_html}</div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
