"""Abstract base class for all IndiQuant systematic trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from typing import Any

import pandas as pd


class BaseStrategy(ABC):
    """All strategies consume ONLY strictly past data (<= as_of) and output target weights or None."""

    name: str = "base_strategy"
    version: str = "1.0.0"

    def reset(self) -> None:  # noqa: B027
        """Reset any stateful strategy trackers before a new backtest run."""

    @abstractmethod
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
        """Return target portfolio weights keyed by security_id, or None if not rebalancing on `as_of`."""

    def get_parameters(self) -> dict[str, Any]:
        return {}
