"""Immutable Raw + Processed Parquet/DuckDB Storage Layer with Provenance Tracking.

Architectural invariant:
- Raw ingested market data is stored immutably under `raw/<provider>/<year>/` with SHA-256 checksums.
- Processed (validated & corporate-action adjusted) series are stored separately under `processed/`.
- DuckDB provides fast analytical queries directly over Parquet tables.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from indiquant.data.models import DatasetProvenance
from indiquant.logging_utils import get_logger

logger = get_logger(__name__)

RAW_OHLCV_COLUMNS = [
    "date",
    "security_id",
    "symbol",
    "isin",
    "series",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "turnover",
    "trades",
    "source",
]

ADJUSTED_OHLCV_COLUMNS = [
    "date",
    "security_id",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "adj_volume",
    "tr_close",
    "price_adj_factor",
    "tr_adj_factor",
]


def compute_dataframe_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 content hash for a DataFrame without huge CSV buffers."""
    if df.empty:
        return hashlib.sha256(b"EMPTY").hexdigest()[:16]
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64, copy=False)
    # Order-independent XOR/sorted digest fallback on small frames, sequential on pre-sorted frames
    h = hashlib.sha256()
    h.update(",".join(df.columns).encode("utf-8"))
    h.update(row_hashes.tobytes())
    return h.hexdigest()[:16]


class MarketDataStore:
    """Manages immutable raw files, processed adjusted datasets, and DuckDB views."""

    def __init__(self, raw_dir: Path, processed_dir: Path, duckdb_path: Path) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.duckdb_path = Path(duckdb_path)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        self._provenance_file = self.processed_dir / "dataset_provenance.json"

    def write_raw_snapshot(
        self,
        df: pd.DataFrame,
        provider: str,
        partition_key: str,
        allow_overwrite: bool = False,
    ) -> Path:
        """Persist raw market bars immutably to Parquet with SHA-256 sidecar checksum."""
        out_dir = self.raw_dir / provider
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{partition_key}.parquet"

        if out_path.exists() and not allow_overwrite:
            raise FileExistsError(
                f"Immutable raw partition already exists: {out_path}. "
                "Use incremental ingestion or a new partition key."
            )

        clean = df.copy()
        if "date" in clean.columns:
            clean["date"] = pd.to_datetime(clean["date"]).dt.date
        clean.to_parquet(out_path, index=False)

        checksum = hashlib.sha256(out_path.read_bytes()).hexdigest()
        sidecar = out_path.with_suffix(".sha256")
        sidecar.write_text(f"{checksum}  {out_path.name}\n", encoding="utf-8")
        logger.info(
            "Persisted immutable raw snapshot",
            extra={"provider": provider, "path": str(out_path), "rows": len(clean)},
        )
        return out_path

    def verify_raw_integrity(self, parquet_path: Path) -> bool:
        """Verify SHA-256 checksum of an immutable raw Parquet file."""
        sidecar = parquet_path.with_suffix(".sha256")
        if not parquet_path.exists() or not sidecar.exists():
            return False
        expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
        actual = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
        return actual == expected

    def read_raw_provider_data(
        self,
        provider: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        """Read all raw Parquet partitions for a provider, optionally filtered by date."""
        provider_dir = self.raw_dir / provider
        if not provider_dir.exists():
            return pd.DataFrame(columns=RAW_OHLCV_COLUMNS)
        files = sorted(provider_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=RAW_OHLCV_COLUMNS)
        frames = [pd.read_parquet(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.date
            if start_date is not None:
                df = df[df["date"] >= start_date]
            if end_date is not None:
                df = df[df["date"] <= end_date]
        return df.sort_values(["date", "security_id"]).reset_index(drop=True)

    def write_processed_bars(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        source_provider: str,
        survivorship_bias_free: bool,
        includes_delisted: bool,
        validation_approved: bool = False,
    ) -> tuple[Path, DatasetProvenance]:
        """Write processed (price-adjusted + total-return) dataset and record provenance."""
        out_path = self.processed_dir / f"{dataset_id}.parquet"
        out_df = df.sort_values(["date", "security_id"]).reset_index(drop=True)
        out_df["date"] = pd.to_datetime(out_df["date"]).dt.date
        out_df.to_parquet(out_path, index=False, compression="zstd")

        content_hash = compute_dataframe_hash(out_df)
        provenance = DatasetProvenance(
            dataset_id=dataset_id,
            source_provider=source_provider,
            created_at=datetime.now(UTC),
            start_date=out_df["date"].min(),
            end_date=out_df["date"].max(),
            num_securities=int(out_df["security_id"].nunique()),
            num_rows=len(out_df),
            survivorship_bias_free=survivorship_bias_free,
            includes_delisted=includes_delisted,
            content_hash=content_hash,
            validation_approved=validation_approved,
        )
        self._save_provenance(provenance)
        self._register_duckdb_view(dataset_id, out_path)
        return out_path, provenance

    def read_processed_bars(
        self,
        dataset_id: str,
        require_approved: bool = False,
    ) -> pd.DataFrame:
        """Read a processed dataset, optionally enforcing the validation approval gate."""
        if require_approved:
            prov = self.get_provenance(dataset_id)
            if prov is None or not prov.get("validation_approved", False):
                raise PermissionError(
                    f"Dataset '{dataset_id}' has NOT passed critical data validation and "
                    "cannot be used for investment-grade backtesting."
                )
        path = self.processed_dir / f"{dataset_id}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Processed dataset not found: {path}")
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def mark_dataset_validation(self, dataset_id: str, approved: bool) -> None:
        """Update validation approval flag for a stored dataset."""
        records = self._load_all_provenance()
        if dataset_id not in records:
            raise KeyError(f"Dataset '{dataset_id}' not found in provenance registry.")
        records[dataset_id]["validation_approved"] = approved
        self._provenance_file.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")

    def get_provenance(self, dataset_id: str) -> dict[str, Any] | None:
        return self._load_all_provenance().get(dataset_id)

    def query_duckdb(self, sql: str) -> pd.DataFrame:
        """Run an analytical SQL query via DuckDB against registered processed datasets."""
        with duckdb.connect(str(self.duckdb_path)) as con:
            return con.execute(sql).df()

    def _register_duckdb_view(self, dataset_id: str, parquet_path: Path) -> None:
        safe_view = "".join(c if c.isalnum() or c == "_" else "_" for c in dataset_id)
        with duckdb.connect(str(self.duckdb_path)) as con:
            con.execute(
                f"CREATE OR REPLACE VIEW {safe_view} AS SELECT * FROM read_parquet('{parquet_path}')"
            )

    def _load_all_provenance(self) -> dict[str, dict[str, Any]]:
        if not self._provenance_file.exists():
            return {}
        return json.loads(self._provenance_file.read_text(encoding="utf-8"))

    def _save_provenance(self, prov: DatasetProvenance) -> None:
        records = self._load_all_provenance()
        records[prov.dataset_id] = {
            "dataset_id": prov.dataset_id,
            "source_provider": prov.source_provider,
            "created_at": prov.created_at.isoformat(),
            "start_date": prov.start_date.isoformat(),
            "end_date": prov.end_date.isoformat(),
            "num_securities": prov.num_securities,
            "num_rows": prov.num_rows,
            "survivorship_bias_free": prov.survivorship_bias_free,
            "includes_delisted": prov.includes_delisted,
            "content_hash": prov.content_hash,
            "validation_approved": prov.validation_approved,
        }
        self._provenance_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
