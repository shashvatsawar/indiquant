"""Official NSE Corporate Actions & Reference Data Ingestion + Deterministic Parser.

Parses official NSE `corporates-corporateActions` JSON records into `CorporateActionRecord`s.
Never silently invents adjustments:
- Splits / Sub-divisions / Consolidations: parsed from explicit "From Rs X To Rs Y" face-value terms.
- Bonus issues: parsed from explicit "Bonus A:B" ratio terms.
- Cash Dividends: parsed from explicit "Rs X Per Share" terms (applied to Total Return / Cash Dividend ledger).
- Rights issues: parsed when both ratio and issue/premium price + face value are explicit; otherwise flagged MANUAL_REVIEW.
- Mergers / Amalgamations / Demergers / Schemes of Arrangement: never guessed from text; tagged for exchange prev_close cross-check or MANUAL_REVIEW.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from indiquant.data.models import (
    AdjustmentReviewStatus,
    CorporateActionRecord,
    CorporateActionType,
)
from indiquant.logging_utils import get_logger

logger = get_logger(__name__)

# Compiled regex patterns for official NSE corporate action subject strings
_RE_SPLIT = re.compile(
    r"(?:split|splt|sub[\s-]*div\w*)[^0-9]*(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)[^0-9]*?\bto\b[^0-9]*(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_CONSOLIDATION = re.compile(
    r"consolidation[^0-9]*(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)[^0-9]*?\bto\b[^0-9]*(?:rs\.?|re\.?|inr)?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_BONUS = re.compile(
    r"bonus(?:\s+issue)?[^0-9]*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_DIVIDEND_WORD = re.compile(r"\b(?:dividend|div\.)\b", re.IGNORECASE)
_RE_DIVIDEND_AMTS = re.compile(
    r"\b(?:dividend|div\.)[^0-9]{0,40}?(?:rs\.?|re\.?|inr)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_RIGHTS_RATIO = re.compile(
    r"rights(?:\s+issue)?[^0-9]*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_RIGHTS_PRICE = re.compile(
    r"@\s*(?:price\s*(?:of\s*)?)?(?:rs\.?|re\.?|inr)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_RIGHTS_PREMIUM = re.compile(
    r"premium\s*(?:of\s*)?(?:rs\.?|re\.?|inr)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_nse_date(val: str | None) -> date | None:
    if not val or val.strip() in ("-", "", "NA", "N/A"):
        return None
    s = val.strip()
    for fmt in ("%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def parse_nse_corporate_action_row(row: dict[str, Any]) -> list[CorporateActionRecord]:
    """Parse a single NSE corporateActions JSON entry into 0, 1, or more CorporateActionRecords.

    Note: NSE occasionally combines multiple actions in one subject (e.g., "Dividend - Rs 5/- Per Share And Bonus 1:1").
    We extract each distinct component cleanly.
    """
    series = str(row.get("series") or "").strip().upper()
    if series and series not in ("EQ", "BE", "BZ", "SM"):
        return []

    isin = str(row.get("isin") or "").strip()
    symbol = str(row.get("symbol") or "").strip()
    if not isin or not isin.startswith("INE"):
        return []

    ex_dt = parse_nse_date(row.get("exDate"))
    if ex_dt is None:
        return []
    rec_dt = parse_nse_date(row.get("recDate"))
    subject = str(row.get("subject") or "").strip()
    if not subject:
        return []

    face_val_raw = str(row.get("faceVal") or "").strip()
    try:
        face_val = float(face_val_raw) if face_val_raw not in ("", "-") else None
    except ValueError:
        face_val = None

    subj_lower = subject.lower()
    base_hash = hashlib.sha1(f"{isin}|{ex_dt.isoformat()}|{subject}".encode()).hexdigest()[:12]
    results: list[CorporateActionRecord] = []

    # 1. Stock Split (Face Value Sub-Division) or Consolidation
    m_split = _RE_SPLIT.search(subject)
    m_cons = _RE_CONSOLIDATION.search(subject) if not m_split else None
    if m_split or m_cons:
        m = m_split or m_cons
        assert m is not None
        old_fv = float(m.group(1))
        new_fv = float(m.group(2))
        if old_fv > 0 and new_fv > 0 and old_fv != new_fv:
            results.append(
                CorporateActionRecord(
                    action_id=f"NSE-{base_hash}-SPL",
                    security_id=isin,
                    ex_date=ex_dt,
                    action_type=CorporateActionType.SPLIT,
                    numerator=old_fv,      # new shares per old share = old_fv / new_fv
                    denominator=new_fv,
                    record_date=rec_dt,
                    source="NSE_API",
                    review_status=AdjustmentReviewStatus.VERIFIED,
                    notes=f"{symbol}: {subject}",
                )
            )
        else:
            results.append(
                CorporateActionRecord(
                    action_id=f"NSE-{base_hash}-SPL",
                    security_id=isin,
                    ex_date=ex_dt,
                    action_type=CorporateActionType.SPLIT,
                    record_date=rec_dt,
                    source="NSE_API",
                    review_status=AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED,
                    notes=f"Unparseable split values ({symbol}): {subject}",
                )
            )
    elif "split" in subj_lower or "sub-division" in subj_lower or "sub division" in subj_lower or "consolidation" in subj_lower:
        results.append(
            CorporateActionRecord(
                action_id=f"NSE-{base_hash}-SPL",
                security_id=isin,
                ex_date=ex_dt,
                action_type=CorporateActionType.SPLIT,
                record_date=rec_dt,
                source="NSE_API",
                review_status=AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED,
                notes=f"Ambiguous split/consolidation text ({symbol}): {subject}",
            )
        )

    # 2. Bonus Issue (exclude Bonus Debentures!)
    m_bonus = _RE_BONUS.search(subject) if "debenture" not in subj_lower else None
    if m_bonus:
        bonus_sh = float(m_bonus.group(1))
        held_sh = float(m_bonus.group(2))
        if bonus_sh > 0 and held_sh > 0:
            results.append(
                CorporateActionRecord(
                    action_id=f"NSE-{base_hash}-BON",
                    security_id=isin,
                    ex_date=ex_dt,
                    action_type=CorporateActionType.BONUS,
                    numerator=bonus_sh,
                    denominator=held_sh,
                    record_date=rec_dt,
                    source="NSE_API",
                    review_status=AdjustmentReviewStatus.VERIFIED,
                    notes=f"{symbol}: {subject}",
                )
            )
    elif "bonus" in subj_lower and "debenture" not in subj_lower:
        results.append(
            CorporateActionRecord(
                action_id=f"NSE-{base_hash}-BON",
                security_id=isin,
                ex_date=ex_dt,
                action_type=CorporateActionType.BONUS,
                record_date=rec_dt,
                source="NSE_API",
                review_status=AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED,
                notes=f"Ambiguous bonus text ({symbol}): {subject}",
            )
        )

    # 3. Cash Dividends (Interim / Final / Special Dividend)
    if _RE_DIVIDEND_WORD.search(subject):
        div_matches = _RE_DIVIDEND_AMTS.findall(subject)
        if div_matches:
            total_div = sum(float(x) for x in div_matches)
            if total_div > 0:
                results.append(
                    CorporateActionRecord(
                        action_id=f"NSE-{base_hash}-DIV",
                        security_id=isin,
                        ex_date=ex_dt,
                        action_type=CorporateActionType.DIVIDEND,
                        cash_amount=total_div,
                        record_date=rec_dt,
                        source="NSE_API",
                        review_status=AdjustmentReviewStatus.VERIFIED,
                        notes=f"{symbol}: {subject}",
                    )
                )

    # 4. Rights Issue
    if "rights" in subj_lower:
        m_rr = _RE_RIGHTS_RATIO.search(subject)
        m_prem = _RE_RIGHTS_PREMIUM.search(subject)
        m_px = _RE_RIGHTS_PRICE.search(subject)
        sub_px: float | None = None
        if m_prem and face_val is not None:
            sub_px = face_val + float(m_prem.group(1))
        elif m_px and "premium" not in subj_lower:
            sub_px = float(m_px.group(1))

        if m_rr and sub_px is not None:
            r_num = float(m_rr.group(1))
            r_den = float(m_rr.group(2))
            results.append(
                CorporateActionRecord(
                    action_id=f"NSE-{base_hash}-RGT",
                    security_id=isin,
                    ex_date=ex_dt,
                    action_type=CorporateActionType.RIGHTS,
                    numerator=r_num,
                    denominator=r_den,
                    subscription_price=sub_px,
                    record_date=rec_dt,
                    source="NSE_API",
                    review_status=AdjustmentReviewStatus.VERIFIED,
                    notes=f"{symbol}: {subject}",
                )
            )
        else:
            results.append(
                CorporateActionRecord(
                    action_id=f"NSE-{base_hash}-RGT",
                    security_id=isin,
                    ex_date=ex_dt,
                    action_type=CorporateActionType.RIGHTS,
                    record_date=rec_dt,
                    source="NSE_API",
                    review_status=AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED,
                    notes=f"Incomplete rights terms ({symbol}): {subject}",
                )
            )

    # 5. Mergers / Amalgamations / Demergers / Spin-offs
    if any(k in subj_lower for k in ("demerger", "spin off", "spin-off", "spinoff")):
        results.append(
            CorporateActionRecord(
                action_id=f"NSE-{base_hash}-DMG",
                security_id=isin,
                ex_date=ex_dt,
                action_type=CorporateActionType.DEMERGER,
                record_date=rec_dt,
                source="NSE_API",
                review_status=AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED,
                notes=f"{symbol}: {subject}",
            )
        )
    elif any(k in subj_lower for k in ("amalgamation", "merger", "scheme of arrangement")):
        results.append(
            CorporateActionRecord(
                action_id=f"NSE-{base_hash}-MRG",
                security_id=isin,
                ex_date=ex_dt,
                action_type=CorporateActionType.MERGER,
                record_date=rec_dt,
                source="NSE_API",
                review_status=AdjustmentReviewStatus.MANUAL_REVIEW_REQUIRED,
                notes=f"{symbol}: {subject}",
            )
        )

    return results


def fetch_nse_corporate_actions_range(
    start_year: int,
    end_year: int,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Download and cache yearly NSE equity corporate action filings."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    all_rows: list[dict[str, Any]] = []
    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        for yr in range(start_year, end_year + 1):
            cache_file = cache_dir / f"nse_ca_{yr}.json"
            if cache_file.exists():
                rows = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                url = (
                    "https://www.nseindia.com/api/corporates-corporateActions"
                    f"?index=equities&from_date=01-01-{yr}&to_date=31-12-{yr}"
                )
                resp = client.get(url)
                resp.raise_for_status()
                rows = resp.json()
                cache_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            all_rows.extend(rows)
    return all_rows


def parse_all_corporate_actions(raw_rows: list[dict[str, Any]]) -> list[CorporateActionRecord]:
    """Deduplicate and parse raw NSE corporate action JSON rows.

    Deduplicates repeated exchange broadcasts for the same (security_id, ex_date, action_type),
    preferring VERIFIED records over MANUAL_REVIEW_REQUIRED records.
    """
    by_key: dict[tuple[Any, ...], CorporateActionRecord] = {}
    for row in raw_rows:
        for rec in parse_nse_corporate_action_row(row):
            if rec.action_type == CorporateActionType.DIVIDEND:
                key: tuple[Any, ...] = (rec.security_id, rec.ex_date, rec.action_type, rec.cash_amount)
            else:
                key = (rec.security_id, rec.ex_date, rec.action_type)
            existing = by_key.get(key)
            if existing is None or (
                existing.review_status != AdjustmentReviewStatus.VERIFIED
                and rec.review_status == AdjustmentReviewStatus.VERIFIED
            ):
                by_key[key] = rec
    return list(by_key.values())


def load_nse_reference_csvs(cache_dir: Path, download_if_missing: bool = False) -> dict[str, pd.DataFrame]:
    """Load cached (or download) official NSE reference CSVs: EQUITY_L, symbolchange, delisted, ind_nifty500list."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    urls = {
        "equity_l": "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "symbolchange": "https://nsearchives.nseindia.com/content/equities/symbolchange.csv",
        "delisted": "https://nsearchives.nseindia.com/content/equities/delisted.csv",
        "nifty500_current": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    }
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.nseindia.com/",
    }
    out: dict[str, pd.DataFrame] = {}
    for key, url in urls.items():
        p = cache_dir / f"{key}.csv"
        if not p.exists() and download_if_missing:
            with httpx.Client(headers=headers, timeout=25.0, follow_redirects=True) as client:
                r = client.get(url)
                if r.status_code == 200:
                    p.write_bytes(r.content)
        if p.exists():
            out[key] = pd.read_csv(p, encoding="utf-8", encoding_errors="replace")
    return out
