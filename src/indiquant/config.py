"""Configuration management with typed Pydantic schemas and environment-based secrets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class PlatformPaths(BaseModel):
    data_root: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    metadata_db: Path = Path("data/metadata/indiquant.db")
    duckdb_path: Path = Path("data/processed/market_data.duckdb")
    quality_reports_dir: Path = Path("data/quality_reports")
    experiments_dir: Path = Path("data/experiments")
    paper_trading_dir: Path = Path("data/paper_trading")
    reports_dir: Path = Path("data/reports")

    def resolve_against(self, base_dir: Path) -> PlatformPaths:
        return PlatformPaths(
            **{
                field: (base_dir / getattr(self, field)).resolve()
                if not getattr(self, field).is_absolute()
                else getattr(self, field)
                for field in self.__class__.model_fields
            }
        )

    def ensure_directories(self) -> None:
        for d in (
            self.data_root,
            self.raw_dir,
            self.processed_dir,
            self.metadata_db.parent,
            self.duckdb_path.parent,
            self.quality_reports_dir,
            self.experiments_dir,
            self.paper_trading_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


class ExecutionSafetyConfig(BaseModel):
    live_trading_enabled: bool = False
    require_validation_approval: bool = True


class PlatformConfig(BaseModel):
    name: str = "IndiQuant Research Platform"
    version: str = "0.1.0"
    base_currency: str = "INR"
    initial_capital_inr: float = 1_000_000.0
    research_hurdle_cagr: float = 0.15
    preferred_target_cagr: float = 0.20
    max_tolerable_drawdown: float = 0.35
    timezone: str = "Asia/Kolkata"
    paths: PlatformPaths = Field(default_factory=PlatformPaths)
    benchmarks: dict[str, Any] = Field(
        default_factory=lambda: {
            "primary": "NIFTY50_TRI",
            "broad": "NIFTY500_TRI",
            "cash_rate_annual": 0.065,
        }
    )
    logging: dict[str, Any] = Field(
        default_factory=lambda: {"level": "INFO", "json_format": False}
    )
    execution_safety: ExecutionSafetyConfig = Field(default_factory=ExecutionSafetyConfig)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_platform_config(config_dir: Path | None = None) -> PlatformConfig:
    """Load platform.yaml and resolve relative paths against project root."""
    if config_dir is None:
        config_dir = Path(__file__).resolve().parents[2] / "configs"
    project_root = config_dir.parent
    raw = load_yaml(config_dir / "platform.yaml")
    merged: dict[str, Any] = {**raw.get("platform", {})}
    if "paths" in raw:
        merged["paths"] = raw["paths"]
    if "benchmarks" in raw:
        merged["benchmarks"] = raw["benchmarks"]
    if "logging" in raw:
        merged["logging"] = raw["logging"]
    if "execution_safety" in raw:
        merged["execution_safety"] = raw["execution_safety"]

    cfg = PlatformConfig.model_validate(merged)
    cfg.paths = cfg.paths.resolve_against(project_root)

    # Hard guard: live trading can NEVER be turned on accidentally
    if cfg.execution_safety.live_trading_enabled:
        raise RuntimeError(
            "Safety violation: live_trading_enabled cannot be true in research platform."
        )
    return cfg


def get_secret(env_var: str, required: bool = False) -> str | None:
    """Fetch secrets exclusively from environment variables (never hardcoded)."""
    val = os.environ.get(env_var)
    if required and not val:
        raise OSError(
            f"Required secret environment variable '{env_var}' is not set."
        )
    return val
