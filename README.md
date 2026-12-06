# IndiQuant — Production-Grade Quantitative Trading Research Platform (Indian Equities)

A modular, configuration-driven Python 3.12+ quantitative research, backtesting, risk management, optimization, and isolated paper-trading platform purpose-built for **Indian equity markets (NSE/BSE)** starting at ₹10,00,000 research capital.

> **Safety & Scientific Integrity:**
> - Live broker execution is **permanently disabled** by hard code guards (`live_trading_enabled: false`).
> - Historical backtest outputs are strictly labeled as simulations, never guaranteed returns.
> - Datasets that fail critical validation checks or rely on survivorship-biased feeds (e.g., Yahoo Finance alone) are **blocked** from investment-grade backtesting.

## Key Capabilities

1. **Historical Data Infrastructure (`indiquant.data`):**
   - Official NSE UDiFF & Legacy CM Bhavcopy adapter (`NSEUDiFFAdapter`), licensed vendor CSV/Parquet importer (`LocalVendorAdapter`), and bias-tagged Yahoo fallback (`YahooFinanceAdapter`).
   - Immutable raw Parquet snapshots with SHA-256 checksums + processed Parquet & DuckDB analytical views.
   - SQLAlchemy Point-in-Time (PIT) `SecurityMaster` tracking permanent ISIN/security IDs across symbol changes, listing/delisting dates, historical index membership, trading suspensions, and PIT liquidity filters.
   - `CorporateActionEngine` handling splits, bonuses, dividends, rights (TERP), mergers/demergers, delistings, and symbol changes — keeping raw prices untouched, separating `adj_close` from `tr_close`, and flagging ambiguous complex corporate actions for manual review.
   - Official `NSETradingCalendar` (2018–2026 holidays + special weekend sessions + monthly F&O expiry Thursdays).

2. **12-Check Data Validation Engine (`indiquant.data.validation`):**
   - Automated checks for missing NSE sessions, missing OHLCV (zero silent interpolation), duplicates, invalid OHLC relationships, negative prices/volumes, abnormal returns, non-exchange timestamps, unadjusted discontinuities, corporate action mismatches, stale prices, suspended trading, cross-source discrepancies, and survivorship-bias auditing.
   - Generates machine-readable JSON and human-readable Markdown quality reports + enforces hard approval gates.

3. **Indian Market Cost & Microstructure Model (`indiquant.costs`):**
   - Exact NSE statutory levies (Equity Delivery 0.1% Buy/Sell STT, 0.015% Buy Stamp Duty, NSE uniform tx charge, SEBI turnover fee, 18% GST, ₹15.93 CDSL/NSDL DP charge, slippage + square-root market impact).
   - Stock Futures (0.05% Sell STT, SEBI ₹15L–20L lot sizes, SPAN+ELM margin, monthly expiry rollover) and SLBM (daily borrow fee + 20% processing + 18% GST).

4. **Event-Driven Backtester & Centralized Risk Engine (`indiquant.backtest`, `indiquant.risk`):**
   - Strict next-bar open execution (zero look-ahead bias), partial fills capped by ADV participation, gross vs. net NAV tracking, corporate action accounting.
   - Centralized `RiskEngine`: position caps, sector limits, volatility targeting, gross/net/leverage caps, soft drawdown throttling, hard drawdown circuit breaker, daily loss halt, pairwise correlation guard, ADV limits, and manual kill-switch.

5. **Three Independent Strategy Families (`indiquant.strategies`):**
   - **Strategy A:** Cross-Sectional Momentum (12-1 baseline, lookback variants, turnover buffer, equal/inverse-vol/rank weighting).
   - **Strategy B:** Time-Series Trend Following (MA crossover, Donchian breakout, composite, efficiency-ratio trend strength, vol-adjusted sizing, benchmark regime filter).
   - **Strategy C:** Cointegration Statistical Arbitrage (Engle–Granger, Benjamini–Hochberg FDR, ADF + KPSS, OU half-life, Fixed OLS vs. Rolling OLS vs. causal Kalman Filter dynamic hedge ratios, Johansen multivariate basket test, rolling breakdown monitor, and explicit Theoretical L/S vs. India Stock Futures/SLBM constraint comparison).

6. **Optimization, Portfolio Comparison, Experiment Tracking, Paper Trading & Dashboards:**
   - Grid, Random, Bayesian (Optuna TPE), Purged Time-Series CV, Walk-Forward Optimization (benchmarked vs. fixed baseline), and parameter stability analysis with strict chronological Train/Val/Test splits.
   - Multi-strategy portfolio combination, correlation matrix, diversification ratio, vol-targeted blends, and market regime breakdown.
   - SQLAlchemy + JSON `ExperimentTracker` recording strategy version, dataset SHA-256 hash, parameters, splits, cost assumptions, metrics, and git commit.
   - Strictly isolated `PaperTradingEngine` with daily P&L ledger, simulated fill reconciliation, and automated alerting.
   - Standalone interactive Plotly HTML dashboard generator + Streamlit UI.

## Local Execution

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Run the full automated test suite
pytest

# 3. Inspect CLI & platform configuration
indiquant info

# 4. Ingest official NSE UDiFF Bhavcopies (requires internet access to nsearchives.nseindia.com)
indiquant ingest-nse --start 2024-07-08 --end 2024-12-31

# 5. Run Data Quality Audit & Approval Gate
python notebooks/01_data_quality_audit.py

# 6. Run Multi-Strategy Research Pipeline & Generate Interactive HTML Dashboard
python notebooks/02_strategy_research_pipeline.py

# 7. Launch Interactive Streamlit Dashboard
streamlit run src/indiquant/reporting/streamlit_app.py
```

## Documentation
- [Implementation Plan & Architecture](docs/implementation_plan.md)
- [Indian Historical Data Provider Assessment](docs/data_provider_assessment.md)
- [Indian Market Execution & Regulatory Constraints](docs/indian_market_constraints.md)
