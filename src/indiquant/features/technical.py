"""Point-in-Time Safe Technical, Momentum, Trend, and Liquidity Features.

Every feature strictly uses observations <= t (never forward-looking).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pivot_field(bars: pd.DataFrame, field: str = "tr_close") -> pd.DataFrame:
    """Pivot long OHLCV bars into a date x security_id matrix."""
    col = field if field in bars.columns else ("adj_close" if "adj_close" in bars.columns else "close")
    try:
        piv = bars.pivot(index="date", columns="security_id", values=col)
    except ValueError:
        piv = bars.pivot_table(index="date", columns="security_id", values=col, aggfunc="last")
    return piv.sort_index()


def compute_returns(prices: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    return prices.pct_change(periods=periods, fill_method=None)


def compute_momentum_12_1(
    prices: pd.DataFrame,
    lookback_days: int = 252,
    skip_recent_days: int = 21,
) -> pd.DataFrame:
    """Compute lookback-minus-skip cumulative return using strictly past data.

    Momentum(t) = Price(t - skip) / Price(t - lookback) - 1.
    """
    if skip_recent_days > 0:
        recent = prices.shift(skip_recent_days)
    else:
        recent = prices
    past = prices.shift(lookback_days)
    return (recent / past) - 1.0


def compute_realized_volatility(
    prices: pd.DataFrame,
    window: int = 63,
    annualization: int = 252,
) -> pd.DataFrame:
    rets = compute_returns(prices, periods=1)
    return rets.rolling(window=window, min_periods=max(10, window // 2)).std() * np.sqrt(annualization)


def compute_moving_averages(prices: pd.DataFrame, fast: int = 50, slow: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    ma_fast = prices.rolling(window=fast, min_periods=fast).mean()
    ma_slow = prices.rolling(window=slow, min_periods=slow).mean()
    return ma_fast, ma_slow


def compute_donchian_channels(
    highs: pd.DataFrame,
    lows: pd.DataFrame,
    entry_window: int = 55,
    exit_window: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return prior-window rolling high (shifted by 1 to avoid same-bar leakage) and exit low."""
    entry_high = highs.shift(1).rolling(window=entry_window, min_periods=entry_window).max()
    exit_low = lows.shift(1).rolling(window=exit_window, min_periods=exit_window).min()
    return entry_high, exit_low


def compute_trend_efficiency_ratio(prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Kaufman Efficiency Ratio in [0, 1] measuring directional trend strength vs noise."""
    net_change = (prices - prices.shift(window)).abs()
    path_length = prices.diff().abs().rolling(window=window, min_periods=window).sum()
    return (net_change / path_length.replace(0.0, np.nan)).clip(0.0, 1.0)


def compute_adv_inr(bars: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Rolling average daily traded value in INR (date x security_id)."""
    if "turnover" not in bars.columns or bars["turnover"].isna().any():
        work = bars.assign(turnover=bars["close"] * bars["volume"])
    else:
        work = bars
    try:
        piv = work.pivot(index="date", columns="security_id", values="turnover").sort_index()
    except ValueError:
        piv = work.pivot_table(index="date", columns="security_id", values="turnover", aggfunc="last").sort_index()
    return piv.rolling(window=window, min_periods=max(5, window // 2)).mean()
