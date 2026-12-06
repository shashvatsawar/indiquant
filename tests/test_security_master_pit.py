"""Tests for Point-in-Time (PIT) Security Master: zero survivorship & zero look-ahead."""

from __future__ import annotations

from datetime import date


def test_pit_security_master_delistings_ipos_and_renames(synthetic_market_fixture) -> None:
    sm = synthetic_market_fixture["security_master"]

    # Symbol rename continuity: IT_A renamed to NEW_IT_A on 2022-07-01
    sid_before = sm.resolve_security_id("IT_A", as_of=date(2022, 6, 15))
    sid_after = sm.resolve_security_id("NEW_IT_A", as_of=date(2022, 7, 15))
    assert sid_before is not None
    assert sid_before == sid_after
    assert sm.get_symbol_as_of(sid_before, as_of=date(2022, 6, 15)) == "IT_A"
    assert sm.get_symbol_as_of(sid_before, as_of=date(2022, 7, 15)) == "NEW_IT_A"

    delist_id = sm.resolve_security_id("DELIST_CORP", as_of=date(2022, 1, 10))
    late_ipo_id = sm.resolve_security_id("LATE_IPO", as_of=date(2023, 6, 1))
    assert delist_id is not None and late_ipo_id is not None

    # On 2022-06-01: DELIST_CORP MUST be included (no survivorship bias), LATE_IPO MUST be excluded (no look-ahead)
    univ_2022 = sm.get_pit_universe(as_of=date(2022, 6, 1), index_name="NIFTY500")
    assert delist_id in univ_2022
    assert late_ipo_id not in univ_2022

    # On 2023-08-01: LATE_IPO is included, DELIST_CORP (delisted 2023-06-15) is excluded
    univ_2023 = sm.get_pit_universe(as_of=date(2023, 8, 1), index_name="NIFTY500")
    assert late_ipo_id in univ_2023
    assert delist_id not in univ_2023
    assert sm.is_suspended(delist_id, date(2023, 7, 1))
