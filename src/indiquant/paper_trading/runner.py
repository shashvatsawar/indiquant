"""Isolated Paper Trading Engine.

SAFETY INVARIANT:
- Strictly isolated from any live broker API or order routing.
- Attempting to pass `live_broker_enabled=True` raises a hard RuntimeError.
- Supports scheduled daily EOD runs, simulated fills, fill reconciliation,
  daily P&L ledger, risk monitoring, persistent JSON state, and alerting.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from indiquant.backtest.events import OrderEvent
from indiquant.backtest.execution import ExecutionMode, ExecutionSimulator
from indiquant.backtest.portfolio import Portfolio
from indiquant.costs.india_costs import ExecutionSegment, IndiaCostModel
from indiquant.data.security_master import SecurityMaster
from indiquant.features.technical import compute_adv_inr, pivot_field
from indiquant.logging_utils import get_logger
from indiquant.risk.engine import RiskConfig, RiskEngine

logger = get_logger(__name__)


@dataclass
class PaperAlert:
    timestamp: str
    severity: str       # "INFO" | "WARNING" | "CRITICAL"
    category: str       # "DRAWDOWN" | "DAILY_LOSS" | "DATA_QUALITY" | "RECONCILIATION" | "RISK_HALT"
    message: str


@dataclass
class ReconciliationEntry:
    trade_date: str
    order_id: str
    security_id: str
    side: str
    quantity: int
    expected_price: float
    simulated_fill_price: float
    slippage_drift_bps: float
    within_tolerance: bool


@dataclass
class PaperTradingConfig:
    initial_capital_inr: float = 1_000_000.0
    state_dir: Path = Path("data/paper_trading")
    execution_mode: ExecutionMode = ExecutionMode.INDIA_CASH_LONG_ONLY
    drawdown_alert_pct: float = 0.10
    daily_loss_alert_pct: float = 0.03
    reconciliation_tolerance_bps: float = 25.0
    live_broker_enabled: bool = False  # HARD SAFETY LOCK — must always be False

    def __post_init__(self) -> None:
        if self.live_broker_enabled:
            raise RuntimeError(
                "HARD SAFETY BLOCK: PaperTradingEngine cannot enable live broker execution."
            )
        self.state_dir = Path(self.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)


class PaperTradingEngine:
    """Runs daily simulated paper-trading cycles with full audit logs and reconciliation."""

    def __init__(
        self,
        config: PaperTradingConfig,
        cost_model: IndiaCostModel | None = None,
        risk_config: RiskConfig | None = None,
    ) -> None:
        self.config = config
        self.cost_model = cost_model or IndiaCostModel()
        self.risk_engine = RiskEngine(risk_config or RiskConfig())
        self.executor = ExecutionSimulator(
            cost_model=self.cost_model,
            execution_mode=config.execution_mode,
        )
        self.portfolio = Portfolio(initial_capital_inr=config.initial_capital_inr)
        self.risk_engine.reset(config.initial_capital_inr)
        self.pending_orders: list[dict[str, Any]] = []
        self.execution_logs: list[dict[str, Any]] = []
        self.daily_pnl_ledger: list[dict[str, Any]] = []
        self.reconciliation_log: list[ReconciliationEntry] = []
        self.alerts: list[PaperAlert] = []
        self._order_seq: int = 0
        self._state_path = config.state_dir / "paper_state.json"

    def _emit_alert(self, severity: str, category: str, message: str) -> None:
        alert = PaperAlert(
            timestamp=datetime.now(UTC).isoformat(),
            severity=severity,
            category=category,
            message=message,
        )
        self.alerts.append(alert)
        logger.warning(f"[PAPER ALERT | {severity} | {category}] {message}")

    def run_daily_cycle(
        self,
        trade_date: date,
        bars_up_to_date: pd.DataFrame,
        strategy: Any,
        security_master: SecurityMaster | None = None,
        data_validation_passed: bool = True,
        benchmark_series: pd.Series | None = None,
    ) -> dict[str, Any]:
        """Execute one complete paper-trading day:
        1. Gate on data validation status.
        2. Simulate fills for previous day's pending orders at today's OPEN & reconcile.
        3. Mark-to-market at today's CLOSE and log Daily P&L + drawdown alerts.
        4. Generate new EOD signals via strategy -> RiskEngine -> queue orders for tomorrow OPEN.
        5. Persist full paper-trading state, execution logs, reconciliation, and alerts.
        """
        if not data_validation_passed:
            self._emit_alert(
                "CRITICAL",
                "DATA_QUALITY",
                f"Data validation failed on {trade_date}; paper trading cycle halted.",
            )
            self.save_state()
            return {"date": str(trade_date), "status": "HALTED_DATA_QUALITY", "nav": self.portfolio.nav}

        df = bars_up_to_date.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df = df[df["date"] <= trade_date]
        today_df = df[df["date"] == trade_date]
        if today_df.empty:
            self._emit_alert("WARNING", "DATA_QUALITY", f"No market bars available for {trade_date}.")
            return {"date": str(trade_date), "status": "NO_DATA", "nav": self.portfolio.nav}

        open_col = "adj_open" if "adj_open" in today_df.columns else "open"
        close_col = "adj_close" if "adj_close" in today_df.columns else "close"
        day_bars: dict[str, dict[str, float]] = {}
        for row in today_df.itertuples():
            day_bars[str(row.security_id)] = {
                "open": float(getattr(row, open_col)),
                "close": float(getattr(row, close_col)),
                "volume": float(row.volume),
                "turnover": float(getattr(row, "turnover", row.close * row.volume)),
            }

        adv_df = compute_adv_inr(df, window=20)
        prev_nav = self.portfolio.nav

        # 1. Execute queued orders from prior EOD at today's open & reconcile expected vs simulated fill
        filled_today = 0
        for raw_ord in self.pending_orders:
            sec_id = raw_ord["security_id"]
            bar = day_bars.get(sec_id)
            if bar is None:
                continue
            order = OrderEvent(
                order_id=raw_ord["order_id"],
                created_date=date.fromisoformat(raw_ord["created_date"]),
                security_id=sec_id,
                side=raw_ord["side"],
                quantity=int(raw_ord["quantity"]),
                segment=ExecutionSegment(raw_ord.get("segment", ExecutionSegment.EQUITY_DELIVERY.value)),
                strategy_name=raw_ord.get("strategy_name", ""),
            )
            adv_val = (
                float(adv_df.loc[trade_date, sec_id])
                if (trade_date in adv_df.index and sec_id in adv_df.columns and np.isfinite(adv_df.loc[trade_date, sec_id]))
                else None
            )
            fill = self.executor.execute_order(order, fill_date=trade_date, bar=bar, adv_20d_inr=adv_val)
            if fill is not None:
                self.portfolio.apply_fill(fill)
                filled_today += 1
                expected_px = float(raw_ord.get("expected_open_proxy", fill.reference_price))
                drift_bps = 10_000.0 * abs(fill.execution_price - expected_px) / max(expected_px, 1e-6)
                within_tol = drift_bps <= self.config.reconciliation_tolerance_bps
                recon = ReconciliationEntry(
                    trade_date=trade_date.isoformat(),
                    order_id=fill.order_id,
                    security_id=fill.security_id,
                    side=fill.side,
                    quantity=fill.filled_quantity,
                    expected_price=expected_px,
                    simulated_fill_price=fill.execution_price,
                    slippage_drift_bps=round(drift_bps, 2),
                    within_tolerance=within_tol,
                )
                self.reconciliation_log.append(recon)
                if not within_tol:
                    self._emit_alert(
                        "WARNING",
                        "RECONCILIATION",
                        f"Fill drift {drift_bps:.1f} bps on {sec_id} exceeds {self.config.reconciliation_tolerance_bps} bps.",
                    )
                self.execution_logs.append(
                    {
                        "fill_date": trade_date.isoformat(),
                        "order_id": fill.order_id,
                        "security_id": fill.security_id,
                        "side": fill.side,
                        "quantity": fill.filled_quantity,
                        "reference_price": fill.reference_price,
                        "execution_price": fill.execution_price,
                        "total_cost_inr": fill.costs.total_cost_inr,
                    }
                )
        self.pending_orders = []

        # 2. Mark-to-market at close & Daily P&L monitoring
        close_prices = {sid: b["close"] for sid, b in day_bars.items()}
        self.portfolio.update_market_prices(close_prices)
        snap = self.portfolio.record_snapshot(trade_date)

        daily_pnl = snap.nav - prev_nav
        daily_ret = daily_pnl / max(prev_nav, 1.0)
        peak_nav = max([self.config.initial_capital_inr] + [e["nav"] for e in self.daily_pnl_ledger] + [snap.nav])
        cur_dd = (peak_nav - snap.nav) / max(peak_nav, 1.0)

        if daily_ret <= -self.config.daily_loss_alert_pct:
            self._emit_alert("CRITICAL", "DAILY_LOSS", f"Paper daily loss {daily_ret:.2%} on {trade_date}.")
        if cur_dd >= self.config.drawdown_alert_pct:
            self._emit_alert("WARNING", "DRAWDOWN", f"Paper drawdown {cur_dd:.2%} reached on {trade_date}.")

        self.daily_pnl_ledger.append(
            {
                "date": trade_date.isoformat(),
                "nav": round(snap.nav, 2),
                "cash": round(snap.cash, 2),
                "market_value": round(snap.market_value, 2),
                "daily_pnl_inr": round(daily_pnl, 2),
                "daily_return_pct": round(daily_ret * 100.0, 4),
                "drawdown_pct": round(cur_dd * 100.0, 4),
                "num_positions": snap.num_positions,
                "fills_today": filled_today,
            }
        )

        # 3. Generate EOD signals & queue orders for NEXT trading day open
        sig_prices = pivot_field(df, "tr_close" if "tr_close" in df.columns else close_col)
        highs = pivot_field(df, "adj_high" if "adj_high" in df.columns else "high")
        lows = pivot_field(df, "adj_low" if "adj_low" in df.columns else "low")
        sector_map = security_master.get_sector_map() if security_master else {}
        pit_universe = (
            security_master.get_pit_universe(as_of=trade_date)
            if security_master
            else sorted(day_bars.keys())
        )

        raw_targets = strategy.generate_targets(
            as_of=trade_date,
            prices=sig_prices.loc[:trade_date],
            pit_universe=pit_universe,
            highs=highs.loc[:trade_date],
            lows=lows.loc[:trade_date],
            adv_20d=adv_df.loc[:trade_date],
            sector_map=sector_map,
            benchmark=benchmark_series.loc[:trade_date] if benchmark_series is not None else None,
            current_positions={sid: p.quantity for sid, p in self.portfolio.positions.items()},
        )

        queued_count = 0
        if raw_targets is not None:
            hist_rets = pd.Series([e["daily_return_pct"] / 100.0 for e in self.daily_pnl_ledger])
            adv_today = adv_df.loc[trade_date].dropna().to_dict() if trade_date in adv_df.index else None
            dec = self.risk_engine.evaluate_targets(
                target_weights=raw_targets,
                current_nav=snap.nav,
                recent_portfolio_returns=hist_rets,
                sector_map=sector_map if sector_map else None,
                adv_map=adv_today,
                allow_short=self.executor.allow_short,
            )
            if dec.halted:
                self._emit_alert("CRITICAL", "RISK_HALT", dec.halt_reason or "RiskEngine halted trading.")

            investable = snap.nav * 0.99
            for sec_id in sorted(set(self.portfolio.positions.keys()) | set(dec.approved_weights.keys())):
                target_w = float(dec.approved_weights.get(sec_id, 0.0))
                cur_qty = self.portfolio.positions[sec_id].quantity if sec_id in self.portfolio.positions else 0
                px = close_prices.get(sec_id, self.portfolio.positions[sec_id].last_price if sec_id in self.portfolio.positions else 0.0)
                if px <= 0:
                    continue
                target_qty = int(np.trunc((target_w * investable) / px))
                diff = target_qty - cur_qty
                if diff == 0:
                    continue
                self._order_seq += 1
                self.pending_orders.append(
                    {
                        "order_id": f"PAPER-{self._order_seq:06d}",
                        "created_date": trade_date.isoformat(),
                        "security_id": sec_id,
                        "side": "BUY" if diff > 0 else "SELL",
                        "quantity": abs(diff),
                        "expected_open_proxy": px,
                        "segment": self.executor.default_segment.value,
                        "strategy_name": getattr(strategy, "name", "unknown"),
                    }
                )
                queued_count += 1

        self.save_state()
        return {
            "date": trade_date.isoformat(),
            "status": "OK",
            "nav": round(snap.nav, 2),
            "daily_pnl_inr": round(daily_pnl, 2),
            "fills_today": filled_today,
            "orders_queued_for_next_open": queued_count,
            "open_positions": len(self.portfolio.positions),
            "alerts_total": len(self.alerts),
        }

    def save_state(self) -> Path:
        payload = {
            "mode": "PAPER_TRADING_ISOLATED_SIMULATION",
            "updated_at": datetime.now(UTC).isoformat(),
            "cash": self.portfolio.cash,
            "nav": self.portfolio.nav,
            "positions": {
                sid: {
                    "quantity": p.quantity,
                    "avg_price": p.avg_price,
                    "last_price": p.last_price,
                    "market_value": p.market_value,
                    "unrealized_pnl": p.unrealized_pnl,
                }
                for sid, p in self.portfolio.positions.items()
            },
            "pending_orders": self.pending_orders,
            "execution_logs": self.execution_logs,
            "daily_pnl_ledger": self.daily_pnl_ledger,
            "reconciliation_log": [asdict(r) for r in self.reconciliation_log],
            "alerts": [asdict(a) for a in self.alerts],
            "cost_summary": self.portfolio.cost_breakdown_summary(),
        }
        self._state_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return self._state_path
