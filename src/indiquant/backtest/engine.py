"""Main Event-Driven Backtesting Engine.

Daily event loop (strict zero look-ahead order):
  For each NSE trading day t:
    1. Apply any ex-date corporate actions BEFORE market open (including scaled cash dividends when using price-adjusted bars).
    2. Execute queued orders from day t-1 (or earlier partial-fill remainders) at day t OPEN.
    3. Mark-to-market positions at day t CLOSE, settle prolonged halts/delistings transparently, and apply SLBM/rollover carry.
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
from indiquant.data.models import CorporateActionRecord, CorporateActionType
from indiquant.data.security_master import SecurityMaster
from indiquant.features.technical import compute_adv_inr, compute_realized_volatility, pivot_field
from indiquant.risk.engine import RiskConfig, RiskEngine


@dataclass
class BacktestConfig:
    initial_capital_inr: float = 1_000_000.0
    execution_mode: ExecutionMode = ExecutionMode.INDIA_CASH_LONG_ONLY
    use_adjusted_prices: bool = True   # Executes on split/bonus/rights-adjusted OHLCV + explicit cash dividends
    price_field_open: str = "adj_open"
    price_field_close: str = "adj_close"
    signal_price_field: str = "tr_close"
    max_adv_participation: float = 0.05
    rebalance_drift_threshold: float = 0.005
    carry_partial_fills_days: int = 2
    cash_buffer_pct: float = 0.01
    halt_liquidation_sessions: int = 60          # Settle positions stuck in non-trading halts >= 60 sessions
    distressed_delisting_recovery_pct: float = 0.50  # Conservative 50% haircut on un-merged terminal disappearances
    eq_series_only_for_entries: bool = True      # Restrict new cash entries to normal rolling-settlement EQ series


@dataclass
class PreparedMarketData:
    """Precomputed market matrices & daily bar lookup for ultra-fast multi-run / walk-forward evaluation."""

    signal_prices: pd.DataFrame
    high_prices: pd.DataFrame
    low_prices: pd.DataFrame
    adv_20d: pd.DataFrame
    vol_20d: pd.DataFrame
    returns_mat: pd.DataFrame
    bars_by_date: dict[date, dict[str, dict[str, float]]]
    eq_sids_by_date: dict[date, set[str]]
    has_series: bool
    date_to_pos: dict[date, int]


@dataclass
class BacktestResult:
    strategy_name: str
    execution_mode: str
    start_date: date
    end_date: date
    initial_capital_inr: float
    equity_curve: pd.DataFrame
    returns: pd.Series
    gross_returns: pd.Series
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

    def prepare_data(self, bars: pd.DataFrame) -> PreparedMarketData:
        """Precompute aligned matrices and O(1) daily bar dictionaries once for reuse across runs."""
        df = bars
        if not isinstance(df["date"].iloc[0], date) or hasattr(df["date"].iloc[0], "hour"):
            df = df.copy()
            df["date"] = pd.to_datetime(df["date"]).dt.date
        if not df["date"].is_monotonic_increasing:
            df = df.sort_values(["date", "security_id"]).reset_index(drop=True)

        open_col = (
            self.config.price_field_open
            if (self.config.use_adjusted_prices and self.config.price_field_open in df.columns)
            else "open"
        )
        close_col = (
            self.config.price_field_close
            if (self.config.use_adjusted_prices and self.config.price_field_close in df.columns)
            else "close"
        )
        sig_col = self.config.signal_price_field if self.config.signal_price_field in df.columns else close_col

        signal_prices = pivot_field(df, sig_col)
        high_prices = pivot_field(
            df, "adj_high" if (self.config.use_adjusted_prices and "adj_high" in df.columns) else "high"
        )
        low_prices = pivot_field(
            df, "adj_low" if (self.config.use_adjusted_prices and "adj_low" in df.columns) else "low"
        )
        adv_20d = compute_adv_inr(df, window=20)
        vol_20d = compute_realized_volatility(signal_prices, window=20) / np.sqrt(252.0)
        returns_mat = signal_prices.pct_change(fill_method=None)

        has_turnover = "turnover" in df.columns
        has_series = "series" in df.columns
        has_paf = "price_adj_factor" in df.columns

        dates_col = df["date"].to_numpy()
        sids_col = df["security_id"].astype(str).to_numpy()
        opens_col = df[open_col].to_numpy(dtype=float)
        closes_col = df[close_col].to_numpy(dtype=float)
        raw_closes_col = df["close"].to_numpy(dtype=float)
        vols_col = df["volume"].to_numpy(dtype=float)
        turns_col = df["turnover"].to_numpy(dtype=float) if has_turnover else (raw_closes_col * vols_col)
        series_col = df["series"].astype(str).to_numpy() if has_series else np.full(len(df), "EQ")
        paf_col = df["price_adj_factor"].to_numpy(dtype=float) if has_paf else np.ones(len(df), dtype=float)

        bars_by_date: dict[date, dict[str, dict[str, float]]] = {}
        eq_sids_by_date: dict[date, set[str]] = {}

        unique_dates, start_idx = np.unique(dates_col, return_index=True)
        end_idx = np.append(start_idx[1:], len(df))
        for dt_val, s_i, e_i in zip(unique_dates, start_idx, end_idx, strict=True):
            day_map: dict[str, dict[str, float]] = {}
            eq_set: set[str] = set()
            for k in range(s_i, e_i):
                sid = sids_col[k]
                day_map[sid] = {
                    "open": float(opens_col[k]),
                    "close": float(closes_col[k]),
                    "raw_close": float(raw_closes_col[k]),
                    "volume": float(vols_col[k]),
                    "turnover": float(turns_col[k]),
                    "paf": float(paf_col[k]),
                }
                if series_col[k] == "EQ":
                    eq_set.add(sid)
            bars_by_date[dt_val] = day_map
            eq_sids_by_date[dt_val] = eq_set

        date_to_pos = {d: idx for idx, d in enumerate(signal_prices.index)}
        return PreparedMarketData(
            signal_prices=signal_prices,
            high_prices=high_prices,
            low_prices=low_prices,
            adv_20d=adv_20d,
            vol_20d=vol_20d,
            returns_mat=returns_mat,
            bars_by_date=bars_by_date,
            eq_sids_by_date=eq_sids_by_date,
            has_series=has_series,
            date_to_pos=date_to_pos,
        )

    def run(
        self,
        strategy: Any,
        bars: pd.DataFrame | None = None,
        security_master: SecurityMaster | None = None,
        corporate_actions: list[CorporateActionRecord] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        benchmark_series: pd.Series | None = None,
        prepared: PreparedMarketData | None = None,
        pit_cache_override: dict[date, list[str]] | None = None,
    ) -> BacktestResult:
        """Run an event-driven backtest of `strategy` over `bars` (or precomputed `prepared`)."""
        if prepared is None:
            if bars is None:
                raise ValueError("Either `bars` or `prepared` must be provided to BacktestEngine.run().")
            prepared = self.prepare_data(bars)

        signal_prices = prepared.signal_prices
        high_prices = prepared.high_prices
        low_prices = prepared.low_prices
        adv_20d = prepared.adv_20d
        vol_20d = prepared.vol_20d
        returns_mat = prepared.returns_mat
        bars_by_date = prepared.bars_by_date
        eq_sids_by_date = prepared.eq_sids_by_date
        has_series = prepared.has_series
        date_to_pos = prepared.date_to_pos

        all_dates = sorted(bars_by_date.keys())
        if start_date:
            all_dates = [d for d in all_dates if d >= start_date]
        if end_date:
            all_dates = [d for d in all_dates if d <= end_date]
        if not all_dates:
            raise ValueError("No trading dates found in requested backtest window.")

        sector_map = security_master.get_sector_map() if security_master else {}
        fno_info = security_master.get_fno_info() if security_master else {}
        lot_sizes = {sid: info[1] for sid, info in fno_info.items()}
        fno_eligible = {sid for sid, info in fno_info.items() if info[0]} if fno_info else None
        if pit_cache_override is not None:
            pit_cache = pit_cache_override
        else:
            all_sec_records = security_master.get_all_securities() if security_master else []
            all_suspensions = security_master.get_all_suspensions() if security_master else []
            pit_fno_only = self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES
            pit_cache = {}
            if security_master is not None:
                for d in all_dates:
                    susp_today = {
                        sp.security_id
                        for sp in all_suspensions
                        if sp.start_date <= d and (sp.end_date is None or sp.end_date >= d)
                    }
                    eq_today = eq_sids_by_date.get(d)
                    pit_cache[d] = sorted(
                        s.security_id
                        for s in all_sec_records
                        if (s.listing_date is None or s.listing_date <= d)
                        and (s.delisting_date is None or s.delisting_date >= d)
                        and (not pit_fno_only or s.is_fno_eligible)
                        and (s.security_id not in susp_today)
                        and (
                            not self.config.eq_series_only_for_entries
                            or not has_series
                            or (eq_today is not None and s.security_id in eq_today)
                        )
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

        ca_by_date: dict[date, list[CorporateActionRecord]] = {}
        merger_dates_by_sec: dict[str, list[date]] = {}
        for ca in corporate_actions or []:
            ca_by_date.setdefault(ca.ex_date, []).append(ca)
            if ca.action_type == CorporateActionType.MERGER:
                merger_dates_by_sec.setdefault(ca.security_id, []).append(ca.ex_date)

        fno_expiry_set = set(self.calendar.monthly_fno_expiry_days(all_dates[0], all_dates[-1]))

        pending_orders: list[tuple[OrderEvent, int]] = []
        order_counter = 0
        holdings_history: list[dict[str, Any]] = []
        risk_breaches: list[dict[str, Any]] = []
        rejected_orders: list[dict[str, Any]] = []
        terminal_liquidations: list[dict[str, Any]] = []
        nav_history: list[tuple[date, float]] = []
        missing_bar_streak: dict[str, int] = {}
        last_seen_paf: dict[str, float] = {}

        if hasattr(strategy, "reset"):
            strategy.reset()

        for dt in all_dates:
            day_bars = bars_by_date[dt]

            # 1. Process pre-open corporate actions
            if dt in ca_by_date:
                for ca in ca_by_date[dt]:
                    if not self.config.use_adjusted_prices:
                        portfolio.apply_corporate_action(ca)
                    elif ca.action_type == CorporateActionType.DELISTING:
                        portfolio.apply_corporate_action(
                            ca, delisting_recovery_pct=self.config.distressed_delisting_recovery_pct
                        )
                    elif ca.action_type == CorporateActionType.DIVIDEND and ca.cash_amount and ca.cash_amount > 0:
                        # Scale per-raw-share dividend to match adjusted-share quantity!
                        pos = portfolio.positions.get(ca.security_id)
                        if pos is not None and pos.quantity != 0:
                            paf = last_seen_paf.get(ca.security_id, 1.0)
                            raw_equiv_shares = pos.quantity * paf
                            # Guard against mis-parsed dividend > 40% of position value
                            max_plausible = 0.40 * abs(pos.market_value)
                            div_cash = raw_equiv_shares * float(ca.cash_amount)
                            if abs(div_cash) <= max_plausible:
                                portfolio.cash += div_cash
                                portfolio.gross_cash += div_cash
                                portfolio.total_dividends_inr += div_cash

            # Track latest price_adj_factor for held / traded securities
            for sid, b in day_bars.items():
                last_seen_paf[sid] = b["paf"]

            # 2. Execute queued orders from previous EOD at today's OPEN
            next_pending: list[tuple[OrderEvent, int]] = []
            ordered_queue = sorted(pending_orders, key=lambda x: 0 if x[0].side == "SELL" else 1)
            for order, ttl in ordered_queue:
                bar = day_bars.get(order.security_id)
                if bar is None:
                    if ttl > 1:
                        next_pending.append((order, ttl - 1))
                    else:
                        rejected_orders.append(
                            {"date": str(dt), "security_id": order.security_id, "reason": "No market bar"}
                        )
                    continue

                adv_val = (
                    float(adv_20d.loc[dt, order.security_id])
                    if (
                        dt in adv_20d.index
                        and order.security_id in adv_20d.columns
                        and np.isfinite(adv_20d.loc[dt, order.security_id])
                    )
                    else None
                )
                dvol = (
                    float(vol_20d.loc[dt, order.security_id])
                    if (
                        dt in vol_20d.index
                        and order.security_id in vol_20d.columns
                        and np.isfinite(vol_20d.loc[dt, order.security_id])
                    )
                    else 0.02
                )

                if order.side == "BUY" and self.config.execution_mode == ExecutionMode.INDIA_CASH_LONG_ONLY:
                    open_px = bar["open"]
                    max_affordable = int(np.floor(max(0.0, portfolio.cash * (1.0 - 0.005)) / max(open_px, 1e-6)))
                    if max_affordable <= 0:
                        rejected_orders.append(
                            {"date": str(dt), "security_id": order.security_id, "reason": "Insufficient cash"}
                        )
                        continue
                    order.quantity = min(order.quantity, max_affordable)

                if self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES:
                    sched = self.cost_model.get_schedule(ExecutionSegment.STOCK_FUTURES)
                    req_margin = order.quantity * bar["open"] * sched.span_plus_elm_margin_pct
                    avail_margin = max(0.0, portfolio.nav - portfolio.margin_used)
                    cur_qty = (
                        portfolio.positions[order.security_id].quantity
                        if order.security_id in portfolio.positions
                        else 0
                    )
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

            # 3. Mark-to-market at day t CLOSE + check prolonged halts/delistings
            close_prices = {sid: b["close"] for sid, b in day_bars.items()}
            portfolio.update_market_prices(close_prices)

            for held_sid in list(portfolio.positions.keys()):
                if held_sid in day_bars and day_bars[held_sid]["volume"] > 0:
                    missing_bar_streak[held_sid] = 0
                else:
                    missing_bar_streak[held_sid] = missing_bar_streak.get(held_sid, 0) + 1
                    if missing_bar_streak[held_sid] >= self.config.halt_liquidation_sessions:
                        # Check if halted due to an official merger/amalgamation within +-45 days
                        m_dates = merger_dates_by_sec.get(held_sid, [])
                        is_merger = any(abs((dt - md).days) <= 120 for md in m_dates)
                        rec_pct = 1.0 if is_merger else self.config.distressed_delisting_recovery_pct
                        pos = portfolio.positions[held_sid]
                        terminal_liquidations.append(
                            {
                                "date": str(dt),
                                "security_id": held_sid,
                                "quantity": pos.quantity,
                                "last_price": pos.last_price,
                                "recovery_pct": rec_pct,
                                "reason": "MERGER_SETTLEMENT" if is_merger else "PROLONGED_HALT_OR_DELISTING_WRITEDOWN",
                            }
                        )
                        portfolio.apply_corporate_action(
                            CorporateActionRecord(
                                action_id=f"TERM-{held_sid}-{dt}",
                                security_id=held_sid,
                                ex_date=dt,
                                action_type=CorporateActionType.DELISTING,
                            ),
                            delisting_recovery_pct=rec_pct,
                        )
                        missing_bar_streak.pop(held_sid, None)

            if self.config.execution_mode == ExecutionMode.INDIA_SLBM_CASH and portfolio.short_notional > 0:
                borrow_cost = self.cost_model.calculate_daily_slbm_borrow_cost(portfolio.short_notional)
                portfolio.charge_carry_or_rollover(borrow_cost)

            if (
                self.config.execution_mode == ExecutionMode.INDIA_STOCK_FUTURES
                and dt in fno_expiry_set
                and portfolio.gross_notional > 0
            ):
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
                pit_universe = (
                    sorted(eq_sids_by_date.get(dt, set()))
                    if (self.config.eq_series_only_for_entries and has_series)
                    else sorted(day_bars.keys())
                )

            t_pos = date_to_pos[dt]
            prices_up_to_t = signal_prices.iloc[: t_pos + 1]
            highs_up_to_t = high_prices.iloc[: t_pos + 1]
            lows_up_to_t = low_prices.iloc[: t_pos + 1]
            adv_up_to_t = adv_20d.iloc[: t_pos + 1]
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

            if raw_targets is None:
                continue

            # 6. Centralized Risk Engine evaluation
            port_nav_series = pd.Series(
                [v for _, v in nav_history],
                index=[d for d, _ in nav_history],
            )
            port_rets = port_nav_series.pct_change().dropna()
            adv_today = adv_20d.iloc[t_pos].dropna().to_dict()

            risk_dec = self.risk_engine.evaluate_targets(
                target_weights=raw_targets,
                current_nav=snap.nav,
                recent_portfolio_returns=port_rets,
                sector_map=sector_map if sector_map else None,
                adv_map=adv_today,
                returns_matrix=returns_mat.iloc[: t_pos + 1],
                allow_short=executor.allow_short,
            )
            if risk_dec.breaches:
                risk_breaches.append({"date": str(dt), "halted": risk_dec.halted, "breaches": risk_dec.breaches})

            approved_weights = risk_dec.approved_weights

            # 7. Convert approved target weights to next-day OrderEvents (queued for t+1 OPEN)
            investable_nav = snap.nav * (1.0 - self.config.cash_buffer_pct)
            all_secs = set(portfolio.positions.keys()) | set(approved_weights.keys())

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
            cost_summary={
                **portfolio.cost_breakdown_summary(),
                "dividends_received_inr": portfolio.total_dividends_inr,
            },
            closed_trade_pnls=portfolio._closed_trade_pnls,
            risk_breaches=risk_breaches,
            rejected_orders=rejected_orders,
            metadata={
                "disclaimer": "HISTORICAL BACKTEST SIMULATION — NOT ACTUAL LIVE RETURNS",
                "terminal_liquidations": terminal_liquidations,
            },
        )
