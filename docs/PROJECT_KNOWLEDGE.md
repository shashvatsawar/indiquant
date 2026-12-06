# IndiQuant: Project Knowledge Base

Single place for everything learned so far. Last updated 2026-12-06. Code state: see `git log`.

## 1. Goal and constraints (from the user)
- Individual quant research operation, India, capital ₹10,00,000, NSE/BSE equities.
- Hurdle 15% net CAGR, preferred 20%+. Tolerates 30-40% historical max drawdown, prefers better risk-adjusted returns.
- No live orders or real money without explicit authorization. `live_trading_enabled` is hard-locked false; `PaperTradingConfig(live_broker_enabled=True)` raises.
- Never fabricate data or results. Never silently interpolate prices or invent corporate-action adjustments.

## 2. Environment
- Python 3.13 venv at `.venv` (project asks for 3.12+). Install: `pip install -e ".[dev,research]"`.
- Sandbox has no network by default. Downloads need an unsandboxed run (user approval).
- Disk was ~3.4 GB free when last checked; raw data is ~0.5 GB. Writing the processed Parquet once failed with "No space left on device".
- `data/` is git-ignored. Re-create it with `scripts/download_nse_15y.py`.

## 3. Verified data sources (all free, all fetched successfully)
| Asset | URL pattern | Notes |
|---|---|---|
| Daily bhavcopy, legacy | `https://nsearchives.nseindia.com/content/historical/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip` | Used up to 2024-07-05. 2011 files have no ISIN/TOTALTRADES; 2012+ do. |
| Daily bhavcopy, UDiFF | `https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip` | From 2024-07-08. Needs a browser-like User-Agent and `Referer: https://www.nseindia.com/`. |
| Corporate actions | `https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date=DD-MM-YYYY&to_date=DD-MM-YYYY` | Works year by year with browser headers. Free text `subject` only: no structured ratios. |
| Reference CSVs | `https://nsearchives.nseindia.com/content/equities/{EQUITY_L,symbolchange,namechange,delisted}.csv`, `.../content/indices/ind_nifty500list.csv` | `ind_nifty500list` is the CURRENT list only (look-ahead if used historically). |
| Index closes (price) | `https://nsearchives.nseindia.com/content/indices/ind_close_all_{DDMMYYYY}.csv` | 404 for 2012-01-02; 200 for 2020 and 2026. |
| Nifty TRI | POST `https://www.niftyindices.com/BackPage/getTotalReturnIndexString` (capital P in BackPage) | `Backpage.aspx/...` returns HTML, not JSON. Body `{"cinfo": "{'name':'NIFTY 500','startDate':'01-Jan-2024','endDate':'31-Dec-2024','indexName':'NIFTY 500'}"}`. Response is a JSON array with `TotalReturnsIndex` and `NTR_Value`. |

What is NOT available free: point-in-time index constituents, point-in-time sector classification, structured corporate-action ratios, delisting recovery values. See `docs/data_provider_assessment.md` for paid options (CMIE Prowess, NSE DotEx). Provider cost figures in that file are rough estimates, not quotes.

## 4. Data gotchas discovered (important)
1. **Face-value splits change the ISIN.** NSDL keeps the first 9 chars (issuer + `01`) and changes the serial (e.g. DIXON `INE935N01012` -> `INE935N01020` on 2021-03-19). Without stitching, split stocks look delisted. Rule used: chain ISINs sharing `isin[:9]` if they never trade on the same day and the gap is <= 20 calendar days. DVR classes (only `INE224E01` had same-day overlap) keep full ISINs.
2. **Multi-year gaps are separate lives** (e.g. DHFL 2021 -> PIRAMALFIN 2025). Do not stitch.
3. **ISIN characters 9-10 are the security type.** Keep `01` and `10` (ordinary equity). `20` = rights entitlement, `13` = warrant, others preferred/debt. 236 such ISINs excluded.
4. **NSE corporate-action text is messy.** Examples: `Fv Splt Frm Rs 10 To Re 1`, `Face Value Split Rs 10 To Re 1` (no "From"), `Bonus Debentures 1:1` (must NOT be an equity bonus), `Sub-Division` (must not match "dividend"). Combined subjects such as "Split ... And Final Dividend" occur. Parser is `src/indiquant/data/ingestion/nse_corporate_actions.py`, tests in `tests/test_corporate_actions.py`.
5. **Parsed ratios are cross-checked** against the observed raw ex-date open vs previous close (`verify_market_continuity`). Mismatches are skipped and flagged, not applied.
6. **Calendar:** NSE traded on 2018-11-07, 2021-11-04, 2022-10-24, 2024-11-01, 2025-10-21 (Diwali Muhurat, listed as special sessions), and was closed 2026-01-15 (added to holidays). Pre-2018 holidays are inferred from observed bhavcopy dates in the study script, not from an official list.
7. **Dataset-wide counts** (2012-01-02 to 2026-12-04): 3,700 sessions, 6,279,594 raw rows, 6,277,966 ordinary-equity rows, 3,728 raw ISINs -> 3,208 stitched IDs, 558 delisted/inactive, 322 with symbol changes.
8. **Why an "ever-liquid" prefilter is safe:** a stock whose single-day turnover never reached the ₹2 Cr threshold cannot have a 20-day mean above it, so dropping it is lossless for the ₹2 Cr and ₹5 Cr floors.

## 5. Validation status
`nse_cm_2012_2026_strict` is REJECTED by the 12-check gate: 796 unexplained price discontinuities (critical); 3,405 moves beyond +/-25% (warning, cause not analysed); 200 corporate actions flagged for manual review (106 demergers, 64 mergers, incomplete rights). Confirmed examples: SIEMENS demerger (2025-04, unadjusted); CCAVENUE (2026-10, price ~14 -> ~135 with an ISIN change, no filing found).
Passed: missing sessions, missing OHLCV, duplicates, OHLC relations, negative values, timestamps, stale prices, suspensions, survivorship.

## 6. Results so far (real data, 2013-01-01 to 2026-12-04, ₹10 lakh)
See `docs/real_data_momentum_validation_report.md` for tables. Headlines:
- 12-1 momentum, top 15, ₹5 Cr ADV floor, unscaled: net CAGR 23.26%, Sharpe 0.70, max DD 48.75%, worst 12m -36.3%, two-sided turnover 10.5x.
- Same with 18% vol targeting: 16.24%, Sharpe 0.53, max DD 39.03% (about 14.3% after estimated tax).
- Nifty 500 TRI: 13.78%, Sharpe 0.49, max DD 38.1%. Nifty 50 TRI: 12.65%.
- 2x slippage: 22.07%. Top 10 days zeroed: 18.62%. Jump quarantine: identical to baseline (jumps do not touch traded names, but jumps under 35% are undetected).
- Walk-forward: adaptive did not beat fixed 12-1 (mean OOS Sharpe 0.61 vs 0.63).
- Not tested: statistical significance. Assumed, not measured: 50% write-down after 60 halted sessions, tax model (85% realised, flat STCG), 6.5% risk-free, zero brokerage, 10 bps base slippage.
- Verdict: NOT investment-ready.

## 7. Indian execution facts used (research-time, verify before relying)
- Delivery costs modelled: STT 0.1% both sides, stamp 0.015% buy, NSE tx 0.00297%, SEBI 0.0001%, GST 18% on brokerage+exchange+SEBI, DP ₹15.93 per sell. Rates came from web search summaries, not primary circulars. Re-verify.
- No unrestricted overnight cash short selling. Shorting needs stock futures (lot notional ₹15-20 lakh per SEBI rule as found in search) or SLBM. At ₹10 lakh capital a futures pair is not realistically sizeable. Strategy C (stat arb) is therefore research-only (`theoretical_long_short`).
- Tax: STCG 15% to 2024-07-22, 20% after (plus 4% cess). Assumption, verify with a CA.

## 8. Design decisions
- Raw bhavcopy ZIPs cached as downloaded; yearly raw Parquet partitions are write-once with SHA-256 sidecars. Processed (adjusted) data stored separately.
- Price-adjusted series (`adj_*`: splits, bonus, rights) kept distinct from total-return (`tr_close`: also dividends). Backtest signals use `tr_close`; fills use `adj_open`; cash dividends are credited separately, scaled by the price-adjustment factor.
- Signals use data up to t; orders fill at t+1 open, capped at 5% of 20-day ADV, partial fills carry 2 sessions.
- Momentum requires a traded bar on the signal date, >= 90% coverage of the lookback, EQ series, price >= ₹20, ADV floor.
- Sector limit disabled in the real-data run because only unclassified sectors are available (avoids look-ahead from today's sectors).
- `BacktestEngine.prepare_data()` precomputes matrices once so many runs/folds reuse them.

## 9. Known weaknesses / TODO
1. Classify the 796 jumps and 200 flagged actions; measure sensitivity (decision pending with the user: paid data vs manual work).
2. Significance test (block bootstrap) for Sharpe and excess return.
3. Strategies B (trend) and C (stat arb) have NOT been run on real data; only synthetic tests exist. Synthetic test fixtures are for software correctness only, never evidence of returns.
4. Test coverage is 87% overall; ingestion adapters (Yahoo, NSE network paths) are thinly tested. Paper trading is a prototype validated on synthetic data only.
5. Walk-forward folds are few (5) and the parameter grid is small; the adaptive-vs-fixed result is weak evidence either way.
6. Pre-2018 holiday calendar is inferred, not official.
7. Config YAMLs exist but the real-data script hardcodes several parameters (risk limits, grid); move to config.
8. Costs: brokerage set to 0 (discount broker assumption).

## 10. How to reproduce
```
source .venv/bin/activate
pytest -q                                       # 21 tests
python scripts/download_nse_15y.py              # needs network (~320 MB ZIP cache)
python scripts/run_real_nse_momentum_study.py   # ~3-6 min; writes data/reports/*.json and *.html
```

## 11. Process lessons
- Check outputs for implausible numbers before reporting; the first run's 16.8% CAGR was an artifact of the ISIN-split bug (fixed version: 23.3%).
- Do not describe causes you have not verified; the report was corrected twice for this.
- In shell commands, backticks inside double quotes are executed as commands; use write_file for markdown.
