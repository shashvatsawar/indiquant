"""Experiment Tracking Registry ensuring full scientific reproducibility.

Records for every experiment:
- Strategy name & version
- Dataset ID & SHA-256 content hash
- Exact parameters
- Training period & Testing period
- Transaction cost & execution mode assumptions
- Performance metrics
- Git commit hash (or dirty-tree marker)
"""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Column, DateTime, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Session


class ExpBase(DeclarativeBase):
    pass


class ExperimentORM(ExpBase):
    __tablename__ = "experiments"
    experiment_id = Column(String(64), primary_key=True)
    created_at = Column(DateTime, nullable=False)
    strategy_name = Column(String(128), index=True, nullable=False)
    strategy_version = Column(String(32), nullable=False)
    dataset_id = Column(String(128), nullable=False)
    dataset_version_hash = Column(String(64), nullable=False)
    execution_mode = Column(String(64), nullable=False)
    train_period = Column(String(64), nullable=False)
    test_period = Column(String(64), nullable=False)
    code_commit = Column(String(64), nullable=False)
    parameters_json = Column(Text, nullable=False)
    cost_assumptions_json = Column(Text, nullable=False)
    metrics_json = Column(Text, nullable=False)
    notes = Column(Text, default="")


@dataclass
class ExperimentRecord:
    experiment_id: str
    created_at: str
    strategy_name: str
    strategy_version: str
    dataset_id: str
    dataset_version_hash: str
    execution_mode: str
    train_period: str
    test_period: str
    code_commit: str
    parameters: dict[str, Any]
    cost_assumptions: dict[str, Any]
    metrics: dict[str, Any]
    notes: str = ""


def get_git_commit_identifier(repo_dir: Path | None = None) -> str:
    """Return short git SHA + '-dirty' suffix if working tree has uncommitted changes."""
    cwd = str(repo_dir or Path(__file__).resolve().parents[2])
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return f"{sha}-dirty" if status else sha
    except Exception:
        return "uncommitted-local"


class ExperimentTracker:
    """Persists experiments to SQLite/PostgreSQL and individual JSON artifacts."""

    def __init__(self, db_path: Path, artifacts_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.db_path}", future=True)
        ExpBase.metadata.create_all(self.engine)

    def log_experiment(
        self,
        strategy_name: str,
        strategy_version: str,
        dataset_id: str,
        dataset_version_hash: str,
        execution_mode: str,
        parameters: dict[str, Any],
        train_period: str,
        test_period: str,
        cost_assumptions: dict[str, Any],
        metrics: dict[str, Any],
        notes: str = "",
        code_commit: str | None = None,
    ) -> ExperimentRecord:
        exp_id = f"EXP-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        now = datetime.now(UTC)
        commit = code_commit or get_git_commit_identifier()

        rec = ExperimentRecord(
            experiment_id=exp_id,
            created_at=now.isoformat(),
            strategy_name=strategy_name,
            strategy_version=strategy_version,
            dataset_id=dataset_id,
            dataset_version_hash=dataset_version_hash,
            execution_mode=execution_mode,
            train_period=train_period,
            test_period=test_period,
            code_commit=commit,
            parameters=parameters,
            cost_assumptions=cost_assumptions,
            metrics=metrics,
            notes=notes,
        )

        with Session(self.engine) as session:
            session.add(
                ExperimentORM(
                    experiment_id=exp_id,
                    created_at=now,
                    strategy_name=strategy_name,
                    strategy_version=strategy_version,
                    dataset_id=dataset_id,
                    dataset_version_hash=dataset_version_hash,
                    execution_mode=execution_mode,
                    train_period=train_period,
                    test_period=test_period,
                    code_commit=commit,
                    parameters_json=json.dumps(parameters, default=str),
                    cost_assumptions_json=json.dumps(cost_assumptions, default=str),
                    metrics_json=json.dumps(metrics, default=str),
                    notes=notes,
                )
            )
            session.commit()

        out_json = self.artifacts_dir / f"{exp_id}.json"
        out_json.write_text(json.dumps(asdict(rec), indent=2, default=str), encoding="utf-8")
        return rec

    def list_experiments(self, strategy_name: str | None = None) -> list[ExperimentRecord]:
        with Session(self.engine) as session:
            stmt = select(ExperimentORM).order_by(ExperimentORM.created_at.desc())
            if strategy_name:
                stmt = stmt.where(ExperimentORM.strategy_name == strategy_name)
            rows = session.scalars(stmt).all()
            return [
                ExperimentRecord(
                    experiment_id=r.experiment_id,
                    created_at=r.created_at.isoformat(),
                    strategy_name=r.strategy_name,
                    strategy_version=r.strategy_version,
                    dataset_id=r.dataset_id,
                    dataset_version_hash=r.dataset_version_hash,
                    execution_mode=r.execution_mode,
                    train_period=r.train_period,
                    test_period=r.test_period,
                    code_commit=r.code_commit,
                    parameters=json.loads(r.parameters_json),
                    cost_assumptions=json.loads(r.cost_assumptions_json),
                    metrics=json.loads(r.metrics_json),
                    notes=r.notes or "",
                )
                for r in rows
            ]
