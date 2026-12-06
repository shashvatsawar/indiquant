"""Point-in-Time (PIT) Security Master backed by SQLAlchemy (SQLite / PostgreSQL).

Eliminates survivorship bias and look-ahead bias by resolving:
- Permanent security_id / ISIN across symbol changes
- Listing and delisting dates
- Point-in-time index membership
- Trading suspensions
- Point-in-time liquidity and eligibility filters
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    Float,
    Integer,
    String,
    create_engine,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session

from indiquant.data.models import (
    IndexMembershipRecord,
    SecurityRecord,
    SymbolHistoryRecord,
    TradingSuspensionRecord,
)


class Base(DeclarativeBase):
    pass


class SecurityORM(Base):
    __tablename__ = "securities"
    security_id = Column(String(64), primary_key=True)
    isin = Column(String(32), index=True, nullable=False)
    current_symbol = Column(String(32), index=True, nullable=False)
    company_name = Column(String(256), nullable=False)
    exchange = Column(String(16), default="NSE")
    series = Column(String(16), default="EQ")
    sector = Column(String(64), default="UNKNOWN")
    industry = Column(String(128), default="UNKNOWN")
    listing_date = Column(Date, nullable=True)
    delisting_date = Column(Date, nullable=True)
    is_fno_eligible = Column(Boolean, default=False)
    lot_size = Column(Integer, default=1)


class SymbolHistoryORM(Base):
    __tablename__ = "symbol_history"
    id = Column(Integer, primary_key=True, autoincrement=True)
    security_id = Column(String(64), index=True, nullable=False)
    symbol = Column(String(32), index=True, nullable=False)
    effective_from = Column(Date, nullable=False)
    effective_to = Column(Date, nullable=True)


class IndexMembershipORM(Base):
    __tablename__ = "index_membership"
    id = Column(Integer, primary_key=True, autoincrement=True)
    index_name = Column(String(64), index=True, nullable=False)
    security_id = Column(String(64), index=True, nullable=False)
    effective_from = Column(Date, nullable=False)
    effective_to = Column(Date, nullable=True)
    weight = Column(Float, nullable=True)


class TradingSuspensionORM(Base):
    __tablename__ = "trading_suspensions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    security_id = Column(String(64), index=True, nullable=False)
    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=True)
    reason = Column(String(256), default="EXCHANGE_SUSPENSION")


class SecurityMaster:
    """Point-in-time security master supporting SQLite or PostgreSQL via SQLAlchemy."""

    def __init__(self, db_url_or_path: str | Path) -> None:
        if isinstance(db_url_or_path, Path) or "://" not in str(db_url_or_path):
            p = Path(db_url_or_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{p}"
        else:
            url = str(db_url_or_path)
        self.engine = create_engine(url, future=True)
        Base.metadata.create_all(self.engine)

    def upsert_securities(self, records: Iterable[SecurityRecord]) -> None:
        with Session(self.engine) as session:
            for rec in records:
                obj = session.get(SecurityORM, rec.security_id)
                if obj is None:
                    obj = SecurityORM(security_id=rec.security_id)
                    session.add(obj)
                obj.isin = rec.isin
                obj.current_symbol = rec.current_symbol
                obj.company_name = rec.company_name
                obj.exchange = rec.exchange
                obj.series = rec.series
                obj.sector = rec.sector
                obj.industry = rec.industry
                obj.listing_date = rec.listing_date
                obj.delisting_date = rec.delisting_date
                obj.is_fno_eligible = rec.is_fno_eligible
                obj.lot_size = rec.lot_size
            session.commit()

    def add_symbol_history(self, records: Iterable[SymbolHistoryRecord]) -> None:
        with Session(self.engine) as session:
            for rec in records:
                session.add(
                    SymbolHistoryORM(
                        security_id=rec.security_id,
                        symbol=rec.symbol,
                        effective_from=rec.effective_from,
                        effective_to=rec.effective_to,
                    )
                )
            session.commit()

    def add_index_membership(self, records: Iterable[IndexMembershipRecord]) -> None:
        with Session(self.engine) as session:
            for rec in records:
                session.add(
                    IndexMembershipORM(
                        index_name=rec.index_name,
                        security_id=rec.security_id,
                        effective_from=rec.effective_from,
                        effective_to=rec.effective_to,
                        weight=rec.weight,
                    )
                )
            session.commit()

    def add_suspensions(self, records: Iterable[TradingSuspensionRecord]) -> None:
        with Session(self.engine) as session:
            for rec in records:
                session.add(
                    TradingSuspensionORM(
                        security_id=rec.security_id,
                        start_date=rec.start_date,
                        end_date=rec.end_date,
                        reason=rec.reason,
                    )
                )
            session.commit()

    def resolve_security_id(self, symbol: str, as_of: date) -> str | None:
        """Resolve a historical ticker symbol on date `as_of` to its permanent security_id."""
        with Session(self.engine) as session:
            stmt = select(SymbolHistoryORM).where(
                SymbolHistoryORM.symbol == symbol,
                SymbolHistoryORM.effective_from <= as_of,
            )
            for row in session.scalars(stmt):
                if row.effective_to is None or row.effective_to >= as_of:
                    return row.security_id
            # Fallback to current_symbol if no explicit symbol history was recorded
            sec = session.scalar(
                select(SecurityORM).where(SecurityORM.current_symbol == symbol)
            )
            return sec.security_id if sec else None

    def get_symbol_as_of(self, security_id: str, as_of: date) -> str | None:
        """Return the ticker symbol a security traded under on date `as_of`."""
        with Session(self.engine) as session:
            stmt = select(SymbolHistoryORM).where(
                SymbolHistoryORM.security_id == security_id,
                SymbolHistoryORM.effective_from <= as_of,
            )
            for row in session.scalars(stmt):
                if row.effective_to is None or row.effective_to >= as_of:
                    return row.symbol
            sec = session.get(SecurityORM, security_id)
            return sec.current_symbol if sec else None

    def get_security(self, security_id: str) -> SecurityRecord | None:
        with Session(self.engine) as session:
            obj = session.get(SecurityORM, security_id)
            if obj is None:
                return None
            return SecurityRecord(
                security_id=obj.security_id,
                isin=obj.isin,
                current_symbol=obj.current_symbol,
                company_name=obj.company_name,
                exchange=obj.exchange,
                series=obj.series,
                sector=obj.sector,
                industry=obj.industry,
                listing_date=obj.listing_date,
                delisting_date=obj.delisting_date,
                is_fno_eligible=bool(obj.is_fno_eligible),
                lot_size=int(obj.lot_size or 1),
            )

    def get_all_securities(self) -> list[SecurityRecord]:
        with Session(self.engine) as session:
            rows = session.scalars(select(SecurityORM)).all()
            return [
                SecurityRecord(
                    security_id=o.security_id,
                    isin=o.isin,
                    current_symbol=o.current_symbol,
                    company_name=o.company_name,
                    exchange=o.exchange,
                    series=o.series,
                    sector=o.sector,
                    industry=o.industry,
                    listing_date=o.listing_date,
                    delisting_date=o.delisting_date,
                    is_fno_eligible=bool(o.is_fno_eligible),
                    lot_size=int(o.lot_size or 1),
                )
                for o in rows
            ]

    def get_sector_map(self) -> dict[str, str]:
        return {s.security_id: s.sector for s in self.get_all_securities()}

    def get_fno_info(self) -> dict[str, tuple[bool, int]]:
        return {s.security_id: (s.is_fno_eligible, s.lot_size) for s in self.get_all_securities()}

    def get_all_suspensions(self) -> list[TradingSuspensionRecord]:
        with Session(self.engine) as session:
            rows = session.scalars(select(TradingSuspensionORM)).all()
            return [
                TradingSuspensionRecord(
                    security_id=r.security_id,
                    start_date=r.start_date,
                    end_date=r.end_date,
                    reason=r.reason,
                )
                for r in rows
            ]

    def is_suspended(self, security_id: str, as_of: date) -> bool:
        with Session(self.engine) as session:
            stmt = select(TradingSuspensionORM).where(
                TradingSuspensionORM.security_id == security_id,
                TradingSuspensionORM.start_date <= as_of,
            )
            for row in session.scalars(stmt):
                if row.end_date is None or row.end_date >= as_of:
                    return True
            return False

    def get_pit_universe(
        self,
        as_of: date,
        index_name: str | None = None,
        fno_only: bool = False,
        exclude_suspended: bool = True,
    ) -> list[str]:
        """Return strictly point-in-time eligible security_ids on date `as_of`.

        Guarantees:
        - Securities listed AFTER `as_of` are excluded (zero look-ahead).
        - Securities delisted BEFORE `as_of` are excluded, while securities delisted
          AFTER `as_of` ARE INCLUDED (zero survivorship bias).
        - Suspended securities on `as_of` are excluded when `exclude_suspended=True`.
        - Index membership (when requested) uses historical effective_from/effective_to windows.
        """
        with Session(self.engine) as session:
            securities = session.scalars(select(SecurityORM)).all()

            index_set: set[str] | None = None
            if index_name is not None:
                idx_rows = session.scalars(
                    select(IndexMembershipORM).where(
                        IndexMembershipORM.index_name == index_name,
                        IndexMembershipORM.effective_from <= as_of,
                    )
                ).all()
                index_set = {
                    r.security_id
                    for r in idx_rows
                    if r.effective_to is None or r.effective_to >= as_of
                }

            suspended_set: set[str] = set()
            if exclude_suspended:
                susp_rows = session.scalars(
                    select(TradingSuspensionORM).where(
                        TradingSuspensionORM.start_date <= as_of
                    )
                ).all()
                suspended_set = {
                    r.security_id
                    for r in susp_rows
                    if r.end_date is None or r.end_date >= as_of
                }

            eligible: list[str] = []
            for sec in securities:
                if sec.listing_date is not None and sec.listing_date > as_of:
                    continue
                if sec.delisting_date is not None and sec.delisting_date < as_of:
                    continue
                if fno_only and not sec.is_fno_eligible:
                    continue
                if index_set is not None and sec.security_id not in index_set:
                    continue
                if sec.security_id in suspended_set:
                    continue
                eligible.append(sec.security_id)
            return sorted(eligible)

    def apply_pit_liquidity_filter(
        self,
        bars_up_to_date: pd.DataFrame,
        as_of: date,
        candidate_ids: list[str],
        min_adv_inr: float = 20_000_000.0,
        min_price_inr: float = 20.0,
        min_history_days: int = 60,
        adv_window: int = 20,
    ) -> list[str]:
        """Filter PIT candidates using ONLY market data available up to `as_of`."""
        if bars_up_to_date.empty or not candidate_ids:
            return []
        hist = bars_up_to_date[
            (bars_up_to_date["date"] <= as_of)
            & (bars_up_to_date["security_id"].isin(candidate_ids))
        ]
        if hist.empty:
            return []

        passed: list[str] = []
        for sec_id, grp in hist.groupby("security_id"):
            grp = grp.sort_values("date")
            if len(grp) < min_history_days:
                continue
            latest_close = float(grp["close"].iloc[-1])
            if latest_close < min_price_inr:
                continue
            recent = grp.tail(adv_window)
            if "turnover" in recent.columns and recent["turnover"].notna().all():
                adv = float(recent["turnover"].mean())
            else:
                adv = float((recent["close"] * recent["volume"]).mean())
            if adv >= min_adv_inr:
                passed.append(str(sec_id))
        return sorted(passed)
