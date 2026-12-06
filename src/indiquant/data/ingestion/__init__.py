"""Pluggable historical market data ingestion adapters."""

from indiquant.data.ingestion.base import BaseDataAdapter, IngestionResult
from indiquant.data.ingestion.local_csv import LocalVendorAdapter
from indiquant.data.ingestion.nse_udiff import NSEUDiFFAdapter
from indiquant.data.ingestion.yahoo import YahooFinanceAdapter

__all__ = [
    "BaseDataAdapter",
    "IngestionResult",
    "NSEUDiFFAdapter",
    "LocalVendorAdapter",
    "YahooFinanceAdapter",
]
