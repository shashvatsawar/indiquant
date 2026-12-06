"""Quantitative equity strategies: Cross-Sectional Momentum, Trend Following, Cointegration Stat-Arb."""

from indiquant.strategies.base import BaseStrategy
from indiquant.strategies.momentum import CrossSectionalMomentumStrategy, MomentumConfig
from indiquant.strategies.stat_arb import (
    CointegrationStatArbStrategy,
    KalmanHedgeFilter,
    PairDiagnostics,
    StatArbConfig,
    run_johansen_basket_test,
)
from indiquant.strategies.trend import TimeSeriesTrendStrategy, TrendConfig

__all__ = [
    "BaseStrategy",
    "CointegrationStatArbStrategy",
    "CrossSectionalMomentumStrategy",
    "KalmanHedgeFilter",
    "MomentumConfig",
    "PairDiagnostics",
    "StatArbConfig",
    "TimeSeriesTrendStrategy",
    "TrendConfig",
    "run_johansen_basket_test",
]
