"""Strategy B: Time-Series Trend Following.

Features:
- Configurable signal modes: moving average crossover, Donchian breakout, or composite
- Trend strength filter (Kaufman Efficiency Ratio)
- Volatility-adjusted position sizing
- Trend-based exits (MA cross-down or Donchian low channel breakdown)
- Optional market regime filter (benchmark above slow moving average)
- Configurable lookback horizons (short, medium, long)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from indiquant.strategies.base import BaseStrategy


@dataclass
class TrendConfig:
    signal_type: str = "composite"       # "ma_crossover" | "breakout" | "composite"
    fast_ma_days: int = 50
    slow_ma_days: int = 200
    breakout_entry_days: int = 55
    breakout_exit_days: int = 20
    trend_strength_window: int = 63
    min_trend_strength: float = 0.20
    vol_lookback_days: int = 20
    target_position_vol: float = 0.015
    max_positions: int = 15
    max_position_weight: float = 0.10
    regime_filter_enabled: bool = True
    regime_benchmark_ma_days: int = 200
    min_price_inr: float = 20.0
    min_adv_20d_inr: float = 20_000_000.0
    rebalance_frequency: str = "W"       # "D" | "W" | "M"


class TimeSeriesTrendStrategy(BaseStrategy):
    """Time-series trend following with vol-adjusted sizing and regime filtering."""

    name = "time_series_trend_following"
    version = "1.0.0"

    def __init__(self, config: TrendConfig | None = None) -> None:
        self.config = config or TrendConfig()
        self._last_period: tuple[int, int] | date | None = None
        self._active_trends: set[str] = set()

    def reset(self) -> None:
        self._last_period = None
        self._active_trends = set()

    def get_parameters(self) -> dict[str, Any]:
        return asdict(self.config)

    def _should_evaluate(self, as_of: date) -> bool:
        freq = self.config.rebalance_frequency.upper()
        if freq == "D":
            return True
        if freq == "W":
            iso = as_of.isocalendar()
            period: tuple[int, int] = (iso.year, iso.week)
        else:
            period = (as_of.year, as_of.month)
        if self._last_period != period:
            self._last_period = period
            return True
        return False

    def _efficiency_ratio(self, ser: pd.Series, window: int) -> float:
        sub = ser.tail(window + 1)
        if len(sub) < window + 1:
            return 0.0
        net = abs(float(sub.iloc[-1]) - float(sub.iloc[0]))
        path = float(sub.diff().abs().sum())
        return float(net / path) if path > 1e-9 else 0.0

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
        min_bars = max(cfg.slow_ma_days, cfg.breakout_entry_days + 1, cfg.trend_strength_window + 1)
        if len(prices) < min_bars:
            return None
        if not self._should_evaluate(as_of):
            return None

        # Optional market regime filter (e.g., Nifty 50 TRI > 200d MA)
        regime_bullish = True
        if cfg.regime_filter_enabled and benchmark is not None and len(benchmark) >= cfg.regime_benchmark_ma_days:
            b_clean = benchmark.dropna()
            if len(b_clean) >= cfg.regime_benchmark_ma_days:
                b_ma = float(b_clean.tail(cfg.regime_benchmark_ma_days).mean())
                regime_bullish = float(b_clean.iloc[-1]) >= b_ma

        eligible = [s for s in pit_universe if s in prices.columns]
        if not eligible:
            return {}

        candidates: list[tuple[str, float, float]] = []  # (sec, trend_score, ann_vol)

        for sec in eligible:
            ser = prices[sec].dropna()
            if len(ser) < min_bars:
                self._active_trends.discard(sec)
                continue

            cur_px = float(ser.iloc[-1])
            if cur_px < cfg.min_price_inr:
                self._active_trends.discard(sec)
                continue

            if adv_20d is not None and as_of in adv_20d.index and sec in adv_20d.columns:
                adv = float(adv_20d.loc[as_of, sec])
                if not np.isfinite(adv) or adv < cfg.min_adv_20d_inr:
                    self._active_trends.discard(sec)
                    continue

            fast_ma = float(ser.tail(cfg.fast_ma_days).mean())
            slow_ma = float(ser.tail(cfg.slow_ma_days).mean())
            ma_bull = cur_px > slow_ma and fast_ma > slow_ma

            # Donchian breakout & exit channels (strictly prior bars to avoid same-bar leakage)
            h_ser = highs[sec].dropna() if (highs is not None and sec in highs.columns) else ser
            l_ser = lows[sec].dropna() if (lows is not None and sec in lows.columns) else ser
            prior_high = float(h_ser.iloc[-1 - cfg.breakout_entry_days : -1].max()) if len(h_ser) > cfg.breakout_entry_days else float("inf")
            prior_low = float(l_ser.iloc[-1 - cfg.breakout_exit_days : -1].min()) if len(l_ser) > cfg.breakout_exit_days else 0.0

            breakout_entry = cur_px >= prior_high
            breakout_exit = cur_px <= prior_low

            er = self._efficiency_ratio(ser, cfg.trend_strength_window)
            is_held = sec in self._active_trends or (current_positions or {}).get(sec, 0) > 0

            # Entry / Exit logic
            enter_signal = False
            exit_signal = False

            if cfg.signal_type == "ma_crossover":
                enter_signal = ma_bull and er >= cfg.min_trend_strength
                exit_signal = not ma_bull
            elif cfg.signal_type == "breakout":
                enter_signal = breakout_entry and er >= cfg.min_trend_strength
                exit_signal = breakout_exit
            else:  # composite
                enter_signal = (ma_bull or breakout_entry) and cur_px > slow_ma and er >= cfg.min_trend_strength
                exit_signal = (not ma_bull and breakout_exit) or (cur_px < slow_ma * 0.97)

            if is_held:
                if exit_signal:
                    self._active_trends.discard(sec)
                    continue
            else:
                if not regime_bullish or not enter_signal:
                    continue
                self._active_trends.add(sec)

            # Volatility-adjusted sizing
            rets = ser.pct_change().dropna().tail(cfg.vol_lookback_days)
            ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0)) if len(rets) >= 10 else 0.30
            ann_vol = max(ann_vol, 0.08)
            trend_score = er * ((fast_ma / max(slow_ma, 1e-6)) - 1.0 + 0.05)
            candidates.append((sec, trend_score, ann_vol))

        if not candidates:
            return {}

        # Rank strongest active trends and cap to max_positions
        candidates.sort(key=lambda x: x[1], reverse=True)
        selected = candidates[: cfg.max_positions]

        weights: dict[str, float] = {}
        for sec, _, ann_vol in selected:
            # Target volatility contribution per position
            w = min(cfg.target_position_vol / ann_vol, cfg.max_position_weight)
            weights[sec] = float(w)

        # Normalize if sum exceeds 1.0 (unleveraged cash constraint)
        gross = sum(weights.values())
        if gross > 1.0:
            weights = {s: w / gross for s, w in weights.items()}

        return weights
