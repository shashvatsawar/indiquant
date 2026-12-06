"""Official Nifty Total Return Index (TRI) Ingestion Adapter (`niftyindices.com`).

Fetches daily official Total Return Index (`TotalReturnsIndex`) and Net Total Return (`NTR_Value`)
for NIFTY 50 and NIFTY 500 from Nifty Indices (`BackPage/getTotalReturnIndexString`).
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import httpx
import pandas as pd


def fetch_nifty_tri_history(
    index_name: str,
    start_year: int,
    end_year: int,
    cache_dir: Path,
) -> pd.DataFrame:
    """Download and cache yearly chunks of official Nifty Total Return Index history."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = index_name.lower().replace(" ", "_")

    url = "https://www.niftyindices.com/BackPage/getTotalReturnIndexString"
    headers = {
        "Content-Type": "application/json; charset=UTF-8",
        "X-Requested-With": "XMLHttpRequest",
        "Referer": "https://www.niftyindices.com/reports/historical-data",
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
    }

    records: list[dict] = []
    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        for yr in range(start_year, end_year + 1):
            cache_file = cache_dir / f"{safe_name}_tri_{yr}.json"
            if cache_file.exists():
                chunk = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                cinfo = (
                    f"{{'name':'{index_name}','startDate':'01-Jan-{yr}',"
                    f"'endDate':'31-Dec-{yr}','indexName':'{index_name}'}}"
                )
                resp = client.post(url, content=json.dumps({"cinfo": cinfo}))
                resp.raise_for_status()
                text = resp.text.strip()
                # Endpoint returns either direct JSON array or {"d": "[...]"}
                parsed_json = json.loads(text)
                if isinstance(parsed_json, dict) and "d" in parsed_json:
                    chunk = json.loads(parsed_json["d"])
                else:
                    chunk = parsed_json
                cache_file.write_text(json.dumps(chunk, indent=2), encoding="utf-8")
            records.extend(chunk)

    rows: list[dict] = []
    for r in records:
        dt_str = str(r.get("Date") or "").strip()
        tri_str = str(r.get("TotalReturnsIndex") or "").strip()
        ntr_str = str(r.get("NTR_Value") or "").strip()
        if not dt_str or not tri_str:
            continue
        try:
            dt = datetime.strptime(dt_str, "%d %b %Y").date()
            tri_val = float(tri_str.replace(",", ""))
            ntr_val = float(ntr_str.replace(",", "")) if ntr_str and ntr_str != "-" else None
            rows.append({"date": dt, "tri": tri_val, "ntr": ntr_val, "index_name": index_name})
        except ValueError:
            continue

    if not rows:
        return pd.DataFrame(columns=["date", "tri", "ntr", "index_name"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def load_cached_tri_series(cache_dir: Path, index_name: str, column: str = "tri") -> pd.Series:
    """Read already-cached yearly TRI JSON files without making any network requests."""
    cache_dir = Path(cache_dir)
    safe_name = index_name.lower().replace(" ", "_")
    files = sorted(cache_dir.glob(f"{safe_name}_tri_*.json"))
    rows: list[tuple[date, float]] = []
    for f in files:
        chunk = json.loads(f.read_text(encoding="utf-8"))
        for r in chunk:
            dt_str = str(r.get("Date") or "").strip()
            val_str = str(r.get("TotalReturnsIndex" if column == "tri" else "NTR_Value") or "").strip()
            if not dt_str or not val_str or val_str == "-":
                continue
            try:
                dt = datetime.strptime(dt_str, "%d %b %Y").date()
                rows.append((dt, float(val_str.replace(",", ""))))
            except ValueError:
                continue
    if not rows:
        return pd.Series(dtype=float, name=index_name)
    df = pd.DataFrame(rows, columns=["date", "val"]).drop_duplicates(subset=["date"]).sort_values("date")
    return pd.Series(df["val"].to_numpy(), index=df["date"].tolist(), name=index_name)
