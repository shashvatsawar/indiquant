"""Main Event-Driven Backtesting Engine.

Daily event loop (strict zero look-ahead order):
  For each NSE trading day t:
    1. Apply any ex-date corporate actions BEFORE market open.
    2. Execute queued orders from day t-1 (or earlier partial-fill remainders) at day t OPEN.
    3. Mark-to-market positions at day t CLOSE, apply daily SLBM borrow / futures expiry rollover costs.
    4. Record end-of-day portfolio snapshot & holdings.
    5. Run Strategy.generate_targets(t, history <= t, pit_universe(t)) using ONLY data <= t.
    6. Run RiskEngine.evaluate_targets(...) on proposed weights.
    7. Translate approved target weights into OrderEvents queued for day t+1 OPEN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from indiquant.backtest.events import FillEvent, OrderEvent
from indiquant.backtest.execution import ExecutionMode, ExecutionSimulator
from indiquant.backtest.portfolio import Portfolio
from indiquant.costs.india_costs import ExecutionSegment, IndiaCostModel
from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.models import CorporateActionRecord
from indiquant.data.security_master import SecurityMaster
from indiquant.features.technical import compute_adv_inr, compute_realized_volatility, pivot_field
from indiquant.risk.engine import RiskConfig, RiskEngine


@dataclass
class BacktestConfig:
    initial_capital_inr: float = 1_000_000.0
    execution_mode: ExecutionMode = ExecutionMode.INDIA_CASH_LONG_ONLY
    use_adjusted_prices: bool = True   # If False, executes on raw OHLCV + explicit corporate_actions events
    price_field_open: str = "adj_open"
    price_field_close: str = "adj_close"
    signal_price_field: str = "tr_close"
    max_adv_participation: float = 0.05
    rebalance_drift_threshold: float = 0.005  # Ignore tiny weight drifts < 0.5% to save costs
    carry_partial_fills_days: int = 2
    cash_buffer_pct: float = 0.01       # Keep 1% cash buffer for statutory costs/slippage


@dataclass
class BacktestResult:
    strategy_name: str
    execution_mode: str
    start_date: date
    end_date: date
    initial_capital_inr: float
    equity_curve: pd.DataFrame          # Indexed by date: nav, gross_nav, cash, exposure, turnover, cost
    returns: pd.Series                  # Net daily returns
    gross_returns: pd.Series            # Gross daily returns
    fills: list[FillEvent]
    holdings_history: list[dict[str, Any]]
    cost_summary: dict[str, float]
    closed_trade_pnls: list[float]
    risk_breaches: list[dict[str, Any]] = field(default_factory=list)
    rejected_orders: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class BacktestEngine:
    """Event-driven backtester enforcing PIT universe, next-bar execution, and risk controls."""

    def __init__(
        self,
        config: BacktestConfig | None = None,
        cost_model: IndiaCostModel | None = None,
        risk_config: RiskConfig | None = None,
        calendar: NSETradingCalendar | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.cost_model = cost_model or IndiaCostModel()
        self.risk_engine = RiskEngine(risk_config or RiskConfig())
        self.calendar = calendar or NSETradingCalendar()

    def run(
        self,
        strategy: Any,
        bars: pd.DataFrame,
        security_master: SecurityMaster | None = None,
        corporate_actions: list[CorporateActionRecord] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        benchmark_series: pd.Series | None = None,
    ) -> BacktestResult:
        """Run an event-driven backtest of `strategy` over `bars`."""
        df = bars.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df = df.sort_values(["date", "security_id"]).reset_index(drop=True)

        open_col = self.config.price_field_open if (self.config.use_adjusted_prices and self.config.price_field_open in df.columns) else "open"
        close_col = self.config.price_field_close if (self.config.use_adjusted_prices and self.config.price_field_close in df.columns) else "close"
        sig_col = self.config.signal_price_field if self.config.signal_price_field in df.columns else close_col

        # Precompute matrices indexed by date for fast strictly-past slicing (loc[:t])
        signal_prices = pivot_field(df, sig_col)
        high_prices = pivot_field(df, "adj_high" if (self.config.use_adjusted_prices and "adj_high" in df.columns) else "high")
        low_prices = pivot_field(df, "adj_low" if (self.config.use_adjusted_prices and "adj_low" in df.columns) else "low")
        adv_20d = compute_adv_inr(df, window=20)
        vol_20d = compute_realized_volatility(signal_prices, window=20) / np.sqrt(252.0)
        returns_mat = signal_prices.pct_change(fill_method=None)

        # Group bars by date for O(1) daily market event dispatch
        bars_by_date: dict[date, dict[str, dict[str, float]]] = {}
        for dt, grp in df.groupby("date"):
            day_map: dict[str, dict[str, float]] = {}
            for row in grp.itertuples():
                day_map[str(row.security_id)] = {
                    "open": float(getattr(row, open_col)),
                    "close": float(getattr(row, close_col)),
                    "raw_close": float(row.close),
                    "volume": float(row.volume),
                    "turnover": float(getattr(row, "turnover", row.close * row.volume)),
                }
            bars_by_date[dt] = day_map

        all_dates = sorted(bars_by_date.keys())
        if start_date:
            all_dates = [d for d in all_dates if d >= start_date]
        if end_date:
            all_dates = [d for d in all_dates if d <= end_date]
        if not all_dates:
            raise ValueError("No trading dates found in requested backtest window.")

        # Security master metadata (preloaded once for fast in-memory PIT lookups during daily loop)
        sector_map = security_master.get_sector_map() if security_master else {}
        fno_info = security_master.get_fno_info() if security_master else {}
        lot_sizes = {sid: info[1] for sid, info in fno_info.items()}
        fno_eligible = {sid for sid, info in fno_info.items() if info[0]} if fno_info else None
        all_sec_records = security_master.get_all_securities() if security_master else []
        all_suspensions = security_master.get_all_suspensions() if security_master else []
        pit_fno_only = self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES
        pit_cache: dict[date, list[str]] = {}
        if security_master is not None:
            for d in all_dates:
                susp_today = {
                    sp.security_id
                    for sp in all_suspensions
                    if sp.start_date <= d and (sp.end_date is None or sp.end_date >= d)
                }
                pit_cache[d] = sorted(
                    s.security_id
                    for s in all_sec_records
                    if (s.listing_date is None or s.listing_date <= d)
                    and (s.delisting_date is None or s.delisting_date >= d)
                    and (not pit_fno_only or s.is_fno_eligible)
                    and (s.security_id not in susp_today)
                )

        margin_rate = (
            self.cost_model.get_schedule(ExecutionSegment.STOCK_FUTURES).span_plus_elm_margin_pct
            if self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES
            else 1.0
        )
        portfolio = Portfolio(
            initial_capital_inr=self.config.initial_capital_inr,
            margin_rate=margin_rate,
        )
        self.risk_engine.reset(self.config.initial_capital_inr)

        executor = ExecutionSimulator(
            cost_model=self.cost_model,
            execution_mode=self.config.execution_mode,
            max_adv_participation=self.config.max_adv_participation,
            lot_sizes=lot_sizes,
            fno_eligible=fno_eligible,
        )

        # Map corporate actions by ex_date (applied only when executing on raw prices OR for delistings)
        ca_by_date: dict[date, list[CorporateActionRecord]] = {}
        for ca in corporate_actions or []:
            ca_by_date.setdefault(ca.ex_date, []).append(ca)

        fno_expiry_set = set(self.calendar.monthly_fno_expiry_days(all_dates[0], all_dates[-1]))

        pending_orders: list[tuple[OrderEvent, int]] = []  # (order, remaining_ttl_days)
        order_counter = 0
        holdings_history: list[dict[str, Any]] = []
        risk_breaches: list[dict[str, Any]] = []
        rejected_orders: list[dict[str, Any]] = []
        nav_history: list[tuple[date, float]] = []

        if hasattr(strategy, "reset"):
            strategy.reset()

        for dt in all_dates:
            day_bars = bars_by_date[dt]

            # 1. Process pre-open corporate actions
            if dt in ca_by_date:
                for ca in ca_by_date[dt]:
                    if not self.config.use_adjusted_prices or ca.action_type.value == "DELISTING":
                        portfolio.apply_corporate_action(ca)

            # 2. Execute queued orders from previous EOD at today's OPEN
            next_pending: list[tuple[OrderEvent, int]] = []
            # Execute SELLs before BUYs so cash proceeds settle for buys on same rebalance open
            ordered_queue = sorted(pending_orders, key=lambda x: 0 if x[0].side == "SELL" else 1)
            for order, ttl in ordered_queue:
                bar = day_bars.get(order.security_id)
                if bar is None:
                    if ttl > 1:
                        next_pending.append((order, ttl - 1))
                    else:
                        rejected_orders.append({"date": str(dt), "security_id": order.security_id, "reason": "No market bar"})
                    continue

                adv_val = (
                    float(adv_20d.loc[dt, order.security_id])
                    if (dt in adv_20d.index and order.security_id in adv_20d.columns and np.isfinite(adv_20d.loc[dt, order.security_id]))
                    else None
                )
                dvol = (
                    float(vol_20d.loc[dt, order.security_id])
                    if (dt in vol_20d.index and order.security_id in vol_20d.columns and np.isfinite(vol_20d.loc[dt, order.security_id]))
                    else 0.02
                )

                # Cash / Margin affordability check for BUY orders in non-margin cash mode
                if order.side == "BUY" and self.config.execution_mode == ExecutionMode.INDIA_CASH_LONG_ONLY:
                    open_px = bar["open"]
                    max_affordable = int(np.floor(max(0.0, portfolio.cash * (1.0 - 0.005)) / max(open_px, 1e-6)))
                    if max_affordable <= 0:
                        rejected_orders.append({"date": str(dt), "security_id": order.security_id, "reason": "Insufficient cash"})
                        continue
                    if order.quantity > max_affordable:
                        order.quantity = max_affordable

                # Margin check for stock futures mode (SPAN + Exposure margin)
                if self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES:
                    sched = self.cost_model.get_schedule(ExecutionSegment.STOCK_FUTURES)
                    req_margin = order.quantity * bar["open"] * sched.span_plus_elm_margin_pct
                    avail_margin = max(0.0, portfolio.nav - portfolio.margin_used)
                    # Only block margin if increasing gross exposure
                    cur_qty = portfolio.positions.get(order.security_id).quantity if order.security_id in portfolio.positions else 0
                    signed_delta = order.quantity if order.side == "BUY" else -order.quantity
                    increasing_risk = abs(cur_qty + signed_delta) > abs(cur_qty)
                    if increasing_risk and req_margin > avail_margin:
                        rejected_orders.append(
                            {
                                "date": str(dt),
                                "security_id": order.security_id,
                                "reason": f"Insufficient SPAN+ELM margin: need ₹{req_margin:,.0f}, free ₹{avail_margin:,.0f}",
                            }
                        )
                        continue

                fill = executor.execute_order(
                    order=order,
                    fill_date=dt,
                    bar=bar,
                    adv_20d_inr=adv_val,
                    daily_vol=dvol,
                )
                if fill is not None:
                    portfolio.apply_fill(fill)
                    if fill.unfilled_quantity > 0 and ttl > 1:
                        rem = OrderEvent(
                            order_id=f"{order.order_id}_rem",
                            created_date=order.created_date,
                            security_id=order.security_id,
                            side=order.side,
                            quantity=fill.unfilled_quantity,
                            segment=order.segment,
                            strategy_name=order.strategy_name,
                        )
                        next_pending.append((rem, ttl - 1))
                else:
                    rejected_orders.append(
                        {
                            "date": str(dt),
                            "security_id": order.security_id,
                            "reason": "Zero volume / lot-size / F&O eligibility rejection",
                        }
                    )
            pending_orders = next_pending

            # 3. Mark-to-market at day t CLOSE + apply daily SLBM borrow / futures expiry rollover
            close_prices = {sid: b["close"] for sid, b in day_bars.items()}
            portfolio.update_market_prices(close_prices)

            if self.config.execution_mode == ExecutionMode.INDIA_SLBM_CASH and portfolio.short_notional > 0:
                borrow_cost = self.cost_model.calculate_daily_slbm_borrow_cost(portfolio.short_notional)
                portfolio.charge_carry_or_rollover(borrow_cost)

            if self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES and dt in fno_expiry_set and portfolio.gross_notional > 0:
                roll_cost = self.cost_model.calculate_futures_rollover_cost(portfolio.gross_notional)
                portfolio.charge_carry_or_rollover(roll_cost)

            # 4. Record daily snapshot & holdings
            snap = portfolio.record_snapshot(dt)
            nav_history.append((dt, snap.nav))
            if portfolio.positions:
                holdings_history.append(
                    {
                        "date": dt,
                        "holdings": {
                            sid: {
                                "qty": p.quantity,
                                "price": p.last_price,
                                "value": p.market_value,
                                "weight": p.market_value / max(snap.nav, 1.0),
                            }
                            for sid, p in portfolio.positions.items()
                        },
                    }
                )

            # 5. Strategy signal generation using ONLY history <= dt (zero look-ahead)
            if security_master is not None:
                pit_universe = pit_cache.get(dt, [])
            else:
                pit_universe = sorted(day_bars.keys())

            prices_up_to_t = signal_prices.loc[:dt]
            highs_up_to_t = high_prices.loc[:dt]
            lows_up_to_t = low_prices.loc[:dt]
            adv_up_to_t = adv_20d.loc[:dt]
            bench_up_to_t = benchmark_series.loc[:dt] if benchmark_series is not None else None

            raw_targets = strategy.generate_targets(
                as_of=dt,
                prices=prices_up_to_t,
                pit_universe=pit_universe,
                highs=highs_up_to_t,
                lows=lows_up_to_t,
                adv_20d=adv_up_to_t,
                sector_map=sector_map,
                benchmark=bench_up_to_t,
                current_positions={sid: p.quantity for sid, p in portfolio.positions.items()},
            )

            # None means "no rebalance today — hold existing positions"
            if raw_targets is None:
                continue

            # 6. Centralized Risk Engine evaluation
            port_nav_series = pd.Series(
                [v for _, v in nav_history],
                index=[d for d, _ in nav_history],
            )
            port_rets = port_nav_series.pct_change().dropna()
            adv_today = (
                adv_20d.loc[dt].dropna().to_dict() if dt in adv_20d.index else None
            )

            risk_dec = self.risk_engine.evaluate_targets(
                target_weights=raw_targets,
                current_nav=snap.nav,
                recent_portfolio_returns=port_rets,
                sector_map=sector_map if sector_map else None,
                adv_map=adv_today,
                returns_matrix=returns_mat.loc[:dt],
                allow_short=executor.allow_short,
            )
            if risk_dec.breaches:
                risk_breaches.append({"date": str(dt), "halted": risk_dec.halted, "breaches": risk_dec.breaches})

            approved_weights = risk_dec.approved_weights

            # 7. Convert approved target weights to next-day OrderEvents (queued for t+1 OPEN)
            investable_nav = snap.nav * (1.0 - self.config.cash_buffer_pct)
            all_secs = set(portfolio.positions.keys()) | set(approved_weights.keys())

            # Clear stale pending orders on new rebalance
            pending_orders = []
            for sec_id in sorted(all_secs):
                target_w = float(approved_weights.get(sec_id, 0.0))
                cur_pos = portfolio.positions.get(sec_id)
                cur_qty = cur_pos.quantity if cur_pos else 0
                cur_px = close_prices.get(sec_id, cur_pos.last_price if cur_pos else 0.0)
                if cur_px <= 0 or not np.isfinite(cur_px):
                    continue

                cur_w = (cur_qty * cur_px) / max(snap.nav, 1.0)
                if abs(target_w - cur_w) < self.config.rebalance_drift_threshold and target_w != 0.0:
                    continue

                target_value = target_w * investable_nav
                target_qty = int(np.trunc(target_value / cur_px))

                if self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES:
                    lot = max(1, int(lot_sizes.get(sec_id, 1)))
                    target_qty = int(np.trunc(target_qty / lot)) * lot

                qty_diff = target_qty - cur_qty
                if qty_diff == 0:
                    continue

                order_counter += 1
                side = "BUY" if qty_diff > 0 else "SELL"
                pending_orders.append(
                    (
                        OrderEvent(
                            order_id=f"ORD-{order_counter:06d}",
                            created_date=dt,
                            security_id=sec_id,
                            side=side,
                            quantity=abs(qty_diff),
                            segment=executor.default_segment,
                            strategy_name=getattr(strategy, "name", strategy.__class__.__name__),
                        ),
                        self.config.carry_partial_fills_days,
                    )
                )

        # Assemble equity curve DataFrame
        eq_df = pd.DataFrame(
            [
                {
                    "date": s.trade_date,
                    "nav": s.nav,
                    "gross_nav": s.gross_nav,
                    "cash": s.cash,
                    "market_value": s.market_value,
                    "gross_exposure": s.gross_exposure,
                    "net_exposure": s.net_exposure,
                    "leverage": s.leverage,
                    "num_positions": s.num_positions,
                    "daily_turnover_inr": s.daily_turnover_inr,
                    "daily_cost_inr": s.daily_cost_inr,
                }
                for s in portfolio.snapshots
            ]
        ).set_index("date")

        net_rets = eq_df["nav"].pct_change().fillna(0.0)
        gross_rets = eq_df["gross_nav"].pct_change().fillna(0.0)

        return BacktestResult(
            strategy_name=getattr(strategy, "name", strategy.__class__.__name__),
            execution_mode=self.config.execution_mode.value,
            start_date=all_dates[0],
            end_date=all_dates[-1],
            initial_capital_inr=self.config.initial_capital_inr,
            equity_curve=eq_df,
            returns=net_rets,
            gross_returns=gross_rets,
            fills=portfolio.fills,
            holdings_history=holdings_history,
            cost_summary=portfolio.cost_breakdown_summary(),
            closed_trade_pnls=portfolio._closed_trade_pnls,
            risk_breaches=risk_breaches,
            rejected_orders=rejected_orders,
            metadata={"disclaimer": "HISTORICAL BACKTEST SIMULATION — NOT ACTUAL LIVE RETURNS"},
        )
