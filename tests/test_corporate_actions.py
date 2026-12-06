"""Unit tests for Corporate Actions Engine (splits, bonus, dividends, rights, manual-review demergers)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from indiquant.data.corporate_actions import CorporateActionEngine
from indiquant.data.ingestion.nse_corporate_actions import parse_nse_corporate_action_row
from indiquant.data.models import (
    AdjustmentReviewStatus,
    CorporateActionRecord,
    CorporateActionType,
)


def test_corporate_actions_split_bonus_dividend_rights_and_demerger() -> None:
    raw = pd.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),  # 5-for-1 Split ex-date (price 1000 -> 200)
                date(2024, 1, 3),  # 1:1 Bonus ex-date (price 200 -> 100)
                date(2024, 1, 4),  # ₹10 Cash Dividend ex-date (price 100 -> 90)
                date(2024, 1, 5),  # 1:2 Rights @ ₹60 ex-date (TERP = (2*90 + 1*60)/3 = 80)
                date(2024, 1, 8),  # Complex Demerger WITHOUT verified entitlement -> MUST flag MANUAL_REVIEW
            ],
            "security_id": ["INE_TEST"] * 6,
            "symbol": ["TEST"] * 6,
            "open": [1000.0, 200.0, 100.0, 90.0, 80.0, 75.0],
            "high": [1000.0, 200.0, 100.0, 90.0, 80.0, 75.0],
            "low": [1000.0, 200.0, 100.0, 90.0, 80.0, 75.0],
            "close": [1000.0, 200.0, 100.0, 90.0, 80.0, 75.0],
            "volume": [1000.0, 5000.0, 10000.0, 10000.0, 12000.0, 12000.0],
        }
    )

    actions = [
        CorporateActionRecord(
            action_id="CA1",
            security_id="INE_TEST",
            ex_date=date(2024, 1, 2),
            action_type=CorporateActionType.SPLIT,
            numerator=5.0,
            denominator=1.0,
        ),
        CorporateActionRecord(
            action_id="CA2",
            security_id="INE_TEST",
            ex_date=date(2024, 1, 3),
            action_type=CorporateActionType.BONUS,
            numerator=1.0,
            denominator=1.0,
        ),
        CorporateActionRecord(
            action_id="CA3",
            security_id="INE_TEST",
            ex_date=date(2024, 1, 4),
            action_type=CorporateActionType.DIVIDEND,
            cash_amount=10.0,
        ),
        CorporateActionRecord(
            action_id="CA4",
            security_id="INE_TEST",
            ex_date=date(2024, 1, 5),
            action_type=CorporateActionType.RIGHTS,
            numerator=1.0,
            denominator=2.0,
            subscription_price=60.0,
        ),
        CorporateActionRecord(
            action_id="CA5",
            security_id="INE_TEST",
            ex_date=date(2024, 1, 8),
            action_type=CorporateActionType.DEMERGER,
            entitlement_value_inr=None,  # Missing verified entitlement -> must NOT silently invent!
            review_status=AdjustmentReviewStatus.VERIFIED,
        ),
    ]

    engine = CorporateActionEngine(actions)
    res = engine.apply_adjustments(raw)
    adj = res.adjusted_bars

    # 1. Raw prices MUST be strictly untouched
    assert adj["close"].tolist() == [1000.0, 200.0, 100.0, 90.0, 80.0, 75.0]

    # 2. Complex demerger without verified entitlement MUST be flagged for manual review & skipped
    assert len(res.flagged_issues) == 1
    assert res.flagged_issues[0].action_id == "CA5"
    assert res.flagged_issues[0].severity == "MANUAL_REVIEW"
    assert res.applied_actions_count == 4
    assert res.skipped_unverified_count == 1

    # 3. Check Price-Adjusted vs Total-Return distinction on dividend ex-date (Jan 4):
    # Price-adjusted factor on Jan 1: (1/5) * (1/2) * (80/90) = 0.088888... -> adj_close = 88.8889
    assert adj["adj_close"].iloc[0] == pytest.approx(1000.0 * (1 / 5) * (1 / 2) * (80.0 / 90.0), rel=1e-6)
    # Total-return factor also includes dividend (100 - 10)/100 = 0.90 -> tr_close = 80.0 (zero jump across all 4 CAs!)
    assert adj["tr_close"].iloc[0] == pytest.approx(80.0, rel=1e-6)
    assert adj["tr_close"].iloc[1] == pytest.approx(80.0, rel=1e-6)
    assert adj["tr_close"].iloc[2] == pytest.approx(80.0, rel=1e-6)
    assert adj["tr_close"].iloc[3] == pytest.approx(80.0, rel=1e-6)
    assert adj["tr_close"].iloc[4] == pytest.approx(80.0, rel=1e-6)
    # Price-adjusted series still reflects the ₹10 ex-dividend drop (88.889 -> 80.0), while TR is flat (80 -> 80)
    assert adj["adj_close"].iloc[2] > adj["tr_close"].iloc[2]


def test_nse_corporate_action_subject_parser_and_continuity_guard() -> None:
    # 1. Combined Split + Dividend subject
    recs = parse_nse_corporate_action_row(
        {
            "isin": "INE002A01018",
            "symbol": "TESTCO",
            "series": "EQ",
            "faceVal": "10",
            "exDate": "14-Jun-2024",
            "recDate": "14-Jun-2024",
            "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share And Final Dividend - Rs 15/- Per Share",
        }
    )
    types = {r.action_type: r for r in recs}
    assert CorporateActionType.SPLIT in types
    assert types[CorporateActionType.SPLIT].numerator == 10.0
    assert types[CorporateActionType.SPLIT].denominator == 2.0
    assert CorporateActionType.DIVIDEND in types
    assert types[CorporateActionType.DIVIDEND].cash_amount == 15.0

    # 2. Demerger is NEVER silently invented -> flagged MANUAL_REVIEW_REQUIRED
    dem = parse_nse_corporate_action_row(
        {
            "isin": "INE002A01018",
            "symbol": "RELIANCE",
            "series": "EQ",
            "faceVal": "10",
            "exDate": "20-Jul-2023",
            "recDate": "20-Jul-2023",
            "subject": "Demerger",
        }
    )
    assert len(dem) == 1
    assert dem[0].action_type == CorporateActionType.DEMERGER
    assert dem[0].review_status == AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED

    # 3. Market continuity guard blocks cancelled/bogus split when raw ex-date open did NOT drop
    bars = pd.DataFrame(
        {
            "date": [date(2024, 6, 13), date(2024, 6, 14)],
            "security_id": ["INE002A01018", "INE002A01018"],
            "symbol": ["TESTCO", "TESTCO"],
            "open": [500.0, 502.0],   # Did NOT split 5:1!
            "high": [505.0, 508.0],
            "low": [495.0, 499.0],
            "close": [500.0, 505.0],
            "volume": [10_000.0, 12_000.0],
        }
    )
    eng = CorporateActionEngine([types[CorporateActionType.SPLIT]], verify_market_continuity=True)
    res = eng.apply_adjustments(bars)
    assert res.applied_actions_count == 0
    assert res.skipped_unverified_count == 1
    assert res.adjusted_bars["adj_close"].iloc[0] == pytest.approx(500.0)

    # 4. Pure Sub-Division does NOT falsely match 'div' as a cash dividend
    pure_split = parse_nse_corporate_action_row(
        {
            "isin": "INE002A01018",
            "symbol": "SPLITCO",
            "series": "EQ",
            "faceVal": "10",
            "exDate": "10-Aug-2023",
            "recDate": "10-Aug-2023",
            "subject": "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share",
        }
    )
    assert len(pure_split) == 1
    assert pure_split[0].action_type == CorporateActionType.SPLIT
    assert pure_split[0].review_status == AdjustmentReviewStatus.VERIFIED
    assert pure_split[0].numerator == 10.0 and pure_split[0].denominator == 1.0

    # 5. Abbreviated & 'From'-less NSE historical split strings (SBIN, ASIANPAINT, JSWSTEEL)
    for subj in (
        "Face Value Split Rs.10/- To Re.1/- Per Share",
        "Face Value Split Rs 10 To Re 1",
        " Fv Splt Frm Rs 10 To Re 1",
    ):
        sp = parse_nse_corporate_action_row(
            {"isin": "INE062A01012", "symbol": "SBIN", "series": "EQ", "exDate": "20-Nov-2014", "subject": subj}
        )
        assert len(sp) == 1 and sp[0].review_status == AdjustmentReviewStatus.VERIFIED
        assert sp[0].numerator == 10.0 and sp[0].denominator == 1.0
