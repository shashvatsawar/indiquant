"""Abstract BaseDataAdapter with retry, rate-limiting, caching, and incremental updates."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.storage import MarketDataStore
from indiquant.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    provider: str
    start_date: date
    end_date: date
    fetched_days: int
    skipped_cached_days: int
    failed_days: list[date] = field(default_factory=list)
    total_rows: int = 0
    survivorship_bias_free: bool = False
    warnings: list[str] = field(default_factory=list)


class BaseDataAdapter(ABC):
    """Base class for all historical market data ingestion adapters."""

    provider_name: str = "base"
    survivorship_bias_free: bool = False

    def __init__(
        self,
        store: MarketDataStore,
        calendar: NSETradingCalendar | None = None,
        rate_limit_seconds: float = 0.5,
        cache_dir: Path | None = None,
    ) -> None:
        self.store = store
        self.calendar = calendar or NSETradingCalendar()
        self.rate_limit_seconds = rate_limit_seconds
        self.cache_dir = cache_dir or (store.raw_dir / f"_{self.provider_name}_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request_ts: float = 0.0

    def _respect_rate_limit(self) -> None:
        if self.rate_limit_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.rate_limit_seconds:
            time.sleep(self.rate_limit_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def _partition_exists(self, partition_key: str) -> bool:
        return (self.store.raw_dir / self.provider_name / f"{partition_key}.parquet").exists()

    @abstractmethod
    def ingest(
        self,
        start_date: date,
        end_date: date,
        symbols: list[str] | None = None,
        incremental: bool = True,
        **kwargs: Any,
    ) -> IngestionResult:
        """Fetch raw market data and persist immutably to MarketDataStore."""
