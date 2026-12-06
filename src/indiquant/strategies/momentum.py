"""Strategy A: Cross-Sectional Momentum (12-minus-1 Baseline & Variants).

Features:
- Strictly point-in-time universe and trailing liquidity/price filters
- Configurable lookback (6-1, 9-1, 12-1, 12-0) and skip-recent window
- Monthly / weekly rebalancing (rebalances only on schedule dates; executes next bar open)
- Turnover-reducing hysteresis buffer (keeps incumbents within top_n + buffer)
- Configurable portfolio construction: equal, inverse_volatility, rank_weighted
- Supports both India cash long-only and theoretical long-short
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
    rebalance_frequency: str = "M"      # "M" (month-end) or "W" (week-end)
    top_n: int = 15
    weighting: str = "inverse_volatility"  # "equal" | "inverse_volatility" | "rank_weighted"
    vol_lookback_days: int = 63
    min_price_inr: float = 20.0
    min_adv_20d_inr: float = 20_000_000.0
    min_history_days: int = 260
    turnover_buffer_rank: int = 5
    long_short: bool = False
    long_gross_weight: float = 1.0
    short_gross_weight: float = 0.5


class CrossSectionalMomentumStrategy(BaseStrategy):
    """Cross-sectional momentum strategy for Indian equities."""

    name = "cross_sectional_momentum"
    version = "1.0.0"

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
        if len(prices) < max(cfg.min_history_days, cfg.lookback_days + 1):
            return None

        if not self._is_rebalance_day(as_of):
            return None

        # Strictly use only PIT-eligible columns present in prices
        eligible = [s for s in pit_universe if s in prices.columns]
        if not eligible:
            return {}

        px = prices[eligible]
        scores: dict[str, float] = {}
        vols: dict[str, float] = {}

        for sec in eligible:
            ser = px[sec].dropna()
            if len(ser) < max(cfg.min_history_days, cfg.lookback_days + 1):
                continue
            latest_px = float(ser.iloc[-1])
            if latest_px < cfg.min_price_inr:
                continue

            if adv_20d is not None and as_of in adv_20d.index and sec in adv_20d.columns:
                adv = float(adv_20d.loc[as_of, sec])
                if not np.isfinite(adv) or adv < cfg.min_adv_20d_inr:
                    continue

            # 12-minus-1 momentum: P(t - skip) / P(t - lookback) - 1
            idx_recent = -1 - cfg.skip_recent_days
            idx_past = -1 - cfg.lookback_days
            if abs(idx_past) > len(ser) or abs(idx_recent) > len(ser):
                continue
            p_recent = float(ser.iloc[idx_recent])
            p_past = float(ser.iloc[idx_past])
            if p_past <= 0 or not np.isfinite(p_recent) or not np.isfinite(p_past):
                continue

            mom = (p_recent / p_past) - 1.0
            if not np.isfinite(mom):
                continue

            rets = ser.pct_change().dropna().tail(cfg.vol_lookback_days)
            vol = float(rets.std(ddof=1) * np.sqrt(252.0)) if len(rets) >= 20 else 0.30
            if not np.isfinite(vol) or vol <= 1e-4:
                vol = 0.30

            scores[sec] = mom
            vols[sec] = vol

        if not scores:
            return {}

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        rank_map = {sec: i + 1 for i, (sec, _) in enumerate(ranked)}

        # Turnover buffer: keep existing longs still inside top_n + buffer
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
