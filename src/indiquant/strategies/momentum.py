"""Strategy A: Cross-Sectional Momentum (12-minus-1 Baseline & Variants).

Features:
- Strictly point-in-time universe and trailing liquidity/price filters
- Requires active trading ON `as_of` and >= 90% session coverage over lookback window (never trades stale halted stocks)
- Vectorized matrix calculation across 2,500+ NSE securities
- Configurable lookback (6-1, 9-1, 12-1, 12-0) and skip-recent window
- Monthly / weekly rebalancing (rebalances only on schedule dates; executes next bar open)
- Turnover-reducing hysteresis buffer (keeps incumbents within top_n + buffer)
- Configurable portfolio construction: equal, inverse_volatility, rank_weighted
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from indiquant.strategies.base import BaseStrategy


@dataclass
class MomentumConfig:
    lookback_days: int = 252
    skip_recent_days: int = 21
    rebalance_frequency: str = "M"      # "M" (monthly) or "W" (weekly)
    top_n: int = 15
    weighting: str = "inverse_volatility"  # "equal" | "inverse_volatility" | "rank_weighted"
    vol_lookback_days: int = 63
    min_price_inr: float = 20.0
    min_adv_20d_inr: float = 20_000_000.0
    min_history_days: int = 260
    min_coverage_ratio: float = 0.90    # Must have traded on >= 90% of lookback exchange sessions
    turnover_buffer_rank: int = 5
    long_short: bool = False
    long_gross_weight: float = 1.0
    short_gross_weight: float = 0.5


class CrossSectionalMomentumStrategy(BaseStrategy):
    """Cross-sectional momentum strategy for Indian equities."""

    name = "cross_sectional_momentum"
    version = "1.1.0"

    def __init__(self, config: MomentumConfig | None = None) -> None:
        self.config = config or MomentumConfig()
        self._last_rebalance_period: tuple[int, int] | None = None

    def reset(self) -> None:
        self._last_rebalance_period = None

    def get_parameters(self) -> dict[str, Any]:
        return asdict(self.config)

    def _is_rebalance_day(self, as_of: date) -> bool:
        if self.config.rebalance_frequency.upper() == "W":
            iso = as_of.isocalendar()
            period = (iso.year, iso.week)
        else:
            period = (as_of.year, as_of.month)

        if self._last_rebalance_period is None:
            self._last_rebalance_period = period
            return True
        if period != self._last_rebalance_period:
            self._last_rebalance_period = period
            return True
        return False

    def generate_targets(
        self,
        as_of: date,
        prices: pd.DataFrame,
        pit_universe: list[str],
        highs: pd.DataFrame | None = None,
        lows: pd.DataFrame | None = None,
        adv_20d: pd.DataFrame | None = None,
        sector_map: dict[str, str] | None = None,
        benchmark: pd.Series | None = None,
        current_positions: dict[str, int] | None = None,
    ) -> dict[str, float] | None:
        cfg = self.config
        req_len = max(cfg.min_history_days, cfg.lookback_days + 1)
        if len(prices) < req_len:
            return None

        if not self._is_rebalance_day(as_of):
            return None

        if as_of not in prices.index:
            return None

        eligible = [s for s in pit_universe if s in prices.columns]
        if not eligible:
            return {}

        window = prices[eligible].iloc[-req_len:]

        # 1. Must actually have a valid traded observation ON `as_of` (no stale halted tickers!)
        latest_px = window.iloc[-1]
        active_mask = latest_px.notna() & (latest_px >= cfg.min_price_inr)

        # 2. Must have traded on >= min_coverage_ratio of the lookback window
        lookback_slice = window.iloc[-(cfg.lookback_days + 1) :]
        coverage = lookback_slice.notna().mean(axis=0)
        active_mask &= coverage >= cfg.min_coverage_ratio

        # 3. Point-in-time 20-day Average Daily Traded Value (INR) liquidity filter
        if adv_20d is not None and as_of in adv_20d.index:
            adv_row = adv_20d.loc[as_of].reindex(eligible)
            active_mask &= adv_row.notna() & (adv_row >= cfg.min_adv_20d_inr)

        valid_cols = list(latest_px.index[active_mask])
        if not valid_cols:
            return {}

        # Allow up to 5-session carry ONLY for lookback endpoints (handles occasional 1-2 day non-traded sessions)
        sub = lookback_slice[valid_cols].ffill(limit=5)
        p_recent = sub.iloc[-1 - cfg.skip_recent_days]
        p_past = sub.iloc[0]

        mom_series = (p_recent / p_past.where(p_past > 0)) - 1.0
        mom_series = mom_series.replace([np.inf, -np.inf], np.nan).dropna()
        if mom_series.empty:
            return {}

        # Realized annualized volatility over trailing vol_lookback_days
        vol_slice = window[mom_series.index].tail(cfg.vol_lookback_days + 1)
        rets = vol_slice.pct_change(fill_method=None)
        vol_series = rets.std(ddof=1) * np.sqrt(252.0)
        vol_counts = rets.notna().sum()
        vols: dict[str, float] = {}
        for sec in mom_series.index:
            v = float(vol_series[sec]) if int(vol_counts[sec]) >= 20 and np.isfinite(vol_series[sec]) else 0.30
            vols[sec] = v if v > 1e-4 else 0.30

        ranked = sorted(mom_series.items(), key=lambda kv: float(kv[1]), reverse=True)
        rank_map = {sec: i + 1 for i, (sec, _) in enumerate(ranked)}

        incumbents = [
            sec for sec, qty in (current_positions or {}).items()
            if qty > 0 and sec in rank_map and rank_map[sec] <= (cfg.top_n + cfg.turnover_buffer_rank)
        ]
        selected_longs: list[str] = list(incumbents[: cfg.top_n])
        for sec, _ in ranked:
            if len(selected_longs) >= cfg.top_n:
                break
            if sec not in selected_longs:
                selected_longs.append(sec)

        targets: dict[str, float] = {}
        targets.update(self._allocate_weights(selected_longs, vols, rank_map, cfg.long_gross_weight))

        if cfg.long_short and len(ranked) >= 2 * cfg.top_n:
            bottom_shorts = [sec for sec, _ in ranked[-cfg.top_n :]]
            short_w = self._allocate_weights(bottom_shorts, vols, rank_map, cfg.short_gross_weight)
            for sec, w in short_w.items():
                targets[sec] = -w

        return targets

    def _allocate_weights(
        self,
        selected: list[str],
        vols: dict[str, float],
        rank_map: dict[str, int],
        gross_budget: float,
    ) -> dict[str, float]:
        if not selected:
            return {}
        mode = self.config.weighting
        if mode == "equal":
            raw = {s: 1.0 for s in selected}
        elif mode == "rank_weighted":
            n = len(selected)
            ordered = sorted(selected, key=lambda s: rank_map.get(s, n))
            raw = {s: float(n - idx) for idx, s in enumerate(ordered)}
        else:  # inverse_volatility
            raw = {s: 1.0 / max(vols.get(s, 0.30), 0.05) for s in selected}
        total = sum(raw.values()) or 1.0
        return {s: gross_budget * (v / total) for s, v in raw.items()}
