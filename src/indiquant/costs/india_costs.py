"""Exact Indian Equity Market (NSE) Transaction Cost, Slippage, Futures & SLBM Model.

Models every statutory and microstructure levy transparently:
- Brokerage (discount or percentage with cap)
- Securities Transaction Tax (STT)
- Stamp Duty (buy-side)
- NSE Uniform Exchange Transaction Charges ("true-to-label")
- SEBI Turnover Fees (₹10 / crore)
- GST (18% on brokerage + exchange tx + SEBI turnover)
- CDSL/NSDL DP Charges (₹15.93 per sell ISIN in equity delivery)
- Bid-ask slippage + square-root market impact vs 20d ADV
- Stock futures monthly expiry rollover & SLBM borrowing carry
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from indiquant.config import load_yaml


class ExecutionSegment(StrEnum):
    EQUITY_DELIVERY = "equity_delivery"
    EQUITY_INTRADAY = "equity_intraday"
    STOCK_FUTURES = "stock_futures"
    SLBM = "slbm"


@dataclass(frozen=True)
class SegmentCostSchedule:
    segment: ExecutionSegment
    brokerage_pct: float = 0.0
    brokerage_flat_inr: float = 0.0
    brokerage_max_inr: float = 20.0
    stt_buy_pct: float = 0.001
    stt_sell_pct: float = 0.001
    exchange_tx_pct: float = 0.0000297
    sebi_turnover_pct: float = 0.000001
    stamp_duty_buy_pct: float = 0.00015
    gst_rate: float = 0.18
    dp_charge_per_sell_isin_inr: float = 15.93
    slippage_bps: float = 10.0
    market_impact_coeff: float = 0.10
    max_adv_participation: float = 0.05
    overnight_short_allowed: bool = False
    min_contract_notional_inr: float = 0.0
    span_plus_elm_margin_pct: float = 1.0
    monthly_rollover_cost_bps: float = 0.0
    annual_borrow_fee_pct: float = 0.0
    intermediary_processing_pct: float = 0.20


@dataclass(frozen=True)
class CostBreakdown:
    notional_inr: float
    brokerage_inr: float
    stt_inr: float
    stamp_duty_inr: float
    exchange_tx_inr: float
    sebi_fee_inr: float
    gst_inr: float
    dp_charge_inr: float
    slippage_inr: float

    @property
    def explicit_statutory_and_broker_inr(self) -> float:
        return (
            self.brokerage_inr
            + self.stt_inr
            + self.stamp_duty_inr
            + self.exchange_tx_inr
            + self.sebi_fee_inr
            + self.gst_inr
            + self.dp_charge_inr
        )

    @property
    def total_cost_inr(self) -> float:
        return self.explicit_statutory_and_broker_inr + self.slippage_inr

    @property
    def total_cost_bps(self) -> float:
        if self.notional_inr <= 0:
            return 0.0
        return 10_000.0 * self.total_cost_inr / self.notional_inr


class IndiaCostModel:
    """Computes realistic Indian equity delivery, intraday, futures, and SLBM costs."""

    def __init__(self, schedules: dict[ExecutionSegment, SegmentCostSchedule] | None = None) -> None:
        self.schedules: dict[ExecutionSegment, SegmentCostSchedule] = schedules or self._default_schedules()

    @classmethod
    def from_yaml(cls, path: Path) -> IndiaCostModel:
        raw = load_yaml(path)
        schedules: dict[ExecutionSegment, SegmentCostSchedule] = {}
        for seg in ExecutionSegment:
            cfg = raw.get(seg.value)
            if cfg:
                allowed = set(SegmentCostSchedule.__dataclass_fields__.keys())
                filtered = {k: v for k, v in cfg.items() if k in allowed}
                schedules[seg] = SegmentCostSchedule(segment=seg, **filtered)
        defaults = cls._default_schedules()
        for seg, sched in defaults.items():
            schedules.setdefault(seg, sched)
        return cls(schedules=schedules)

    @staticmethod
    def _default_schedules() -> dict[ExecutionSegment, SegmentCostSchedule]:
        return {
            ExecutionSegment.EQUITY_DELIVERY: SegmentCostSchedule(
                segment=ExecutionSegment.EQUITY_DELIVERY,
                brokerage_pct=0.0,
                stt_buy_pct=0.001,
                stt_sell_pct=0.001,
                exchange_tx_pct=0.0000297,
                sebi_turnover_pct=0.000001,
                stamp_duty_buy_pct=0.00015,
                gst_rate=0.18,
                dp_charge_per_sell_isin_inr=15.93,
                slippage_bps=10.0,
                market_impact_coeff=0.10,
                max_adv_participation=0.05,
                overnight_short_allowed=False,
            ),
            ExecutionSegment.EQUITY_INTRADAY: SegmentCostSchedule(
                segment=ExecutionSegment.EQUITY_INTRADAY,
                brokerage_pct=0.0003,
                brokerage_max_inr=20.0,
                stt_buy_pct=0.0,
                stt_sell_pct=0.00025,
                exchange_tx_pct=0.0000297,
                sebi_turnover_pct=0.000001,
                stamp_duty_buy_pct=0.00003,
                gst_rate=0.18,
                dp_charge_per_sell_isin_inr=0.0,
                slippage_bps=8.0,
                overnight_short_allowed=False,
            ),
            ExecutionSegment.STOCK_FUTURES: SegmentCostSchedule(
                segment=ExecutionSegment.STOCK_FUTURES,
                brokerage_pct=0.0003,
                brokerage_max_inr=20.0,
                stt_buy_pct=0.0,
                stt_sell_pct=0.0005,
                exchange_tx_pct=0.0000173,
                sebi_turnover_pct=0.000001,
                stamp_duty_buy_pct=0.00002,
                gst_rate=0.18,
                dp_charge_per_sell_isin_inr=0.0,
                slippage_bps=8.0,
                min_contract_notional_inr=1_500_000.0,
                span_plus_elm_margin_pct=0.22,
                monthly_rollover_cost_bps=12.0,
                overnight_short_allowed=True,
            ),
            ExecutionSegment.SLBM: SegmentCostSchedule(
                segment=ExecutionSegment.SLBM,
                brokerage_pct=0.0,
                stt_buy_pct=0.001,
                stt_sell_pct=0.001,
                exchange_tx_pct=0.0000297,
                sebi_turnover_pct=0.000001,
                stamp_duty_buy_pct=0.00015,
                gst_rate=0.18,
                dp_charge_per_sell_isin_inr=15.93,
                slippage_bps=12.0,
                annual_borrow_fee_pct=0.08,
                intermediary_processing_pct=0.20,
                overnight_short_allowed=True,
            ),
        }

    def get_schedule(self, segment: ExecutionSegment) -> SegmentCostSchedule:
        return self.schedules[segment]

    def estimate_slippage_bps(
        self,
        notional_inr: float,
        adv_inr: float | None,
        segment: ExecutionSegment = ExecutionSegment.EQUITY_DELIVERY,
        daily_volatility: float = 0.02,
    ) -> float:
        """Compute base spread slippage + square-root market impact in basis points."""
        sched = self.schedules[segment]
        base_bps = sched.slippage_bps
        if adv_inr is None or adv_inr <= 0 or notional_inr <= 0:
            return base_bps
        participation = min(notional_inr / adv_inr, 1.0)
        impact_bps = 10_000.0 * sched.market_impact_coeff * daily_volatility * np.sqrt(participation)
        return float(base_bps + impact_bps)

    def calculate_trade_costs(
        self,
        side: str,
        notional_inr: float,
        segment: ExecutionSegment = ExecutionSegment.EQUITY_DELIVERY,
        adv_inr: float | None = None,
        daily_volatility: float = 0.02,
        include_dp_charge: bool = True,
    ) -> CostBreakdown:
        """Calculate complete Indian statutory, brokerage, DP, and slippage costs for a trade."""
        side_u = side.upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError(f"Invalid order side: {side}")
        notional = abs(float(notional_inr))
        if notional == 0.0:
            return CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        sched = self.schedules[segment]

        # Brokerage
        if sched.brokerage_flat_inr > 0:
            brokerage = sched.brokerage_flat_inr
        elif sched.brokerage_pct > 0:
            brokerage = min(notional * sched.brokerage_pct, sched.brokerage_max_inr)
        else:
            brokerage = 0.0

        stt = notional * (sched.stt_buy_pct if side_u == "BUY" else sched.stt_sell_pct)
        stamp_duty = notional * sched.stamp_duty_buy_pct if side_u == "BUY" else 0.0
        exchange_tx = notional * sched.exchange_tx_pct
        sebi_fee = notional * sched.sebi_turnover_pct
        gst = sched.gst_rate * (brokerage + exchange_tx + sebi_fee)
        dp_charge = (
            sched.dp_charge_per_sell_isin_inr
            if (side_u == "SELL" and include_dp_charge)
            else 0.0
        )

        slip_bps = self.estimate_slippage_bps(notional, adv_inr, segment, daily_volatility)
        slippage_inr = notional * (slip_bps / 10_000.0)

        return CostBreakdown(
            notional_inr=notional,
            brokerage_inr=brokerage,
            stt_inr=stt,
            stamp_duty_inr=stamp_duty,
            exchange_tx_inr=exchange_tx,
            sebi_fee_inr=sebi_fee,
            gst_inr=gst,
            dp_charge_inr=dp_charge,
            slippage_inr=slippage_inr,
        )

    def calculate_daily_slbm_borrow_cost(self, short_notional_inr: float) -> float:
        """Compute daily SLBM borrowing fee + 20% intermediary processing fee + 18% GST."""
        sched = self.schedules[ExecutionSegment.SLBM]
        gross_daily = abs(short_notional_inr) * (sched.annual_borrow_fee_pct / 252.0)
        processing = gross_daily * sched.intermediary_processing_pct
        gst = processing * sched.gst_rate
        return float(gross_daily + processing + gst)

    def calculate_futures_rollover_cost(self, gross_futures_notional_inr: float) -> float:
        """Compute monthly stock-futures rollover spread + statutory friction."""
        sched = self.schedules[ExecutionSegment.STOCK_FUTURES]
        return float(abs(gross_futures_notional_inr) * (sched.monthly_rollover_cost_bps / 10_000.0))
