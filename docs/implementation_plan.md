# IndiQuant Implementation Plan & Architecture

## Architecture Overview

IndiQuant is structured as a modular, configuration-driven Python 3.12+ research platform adhering to strict separation of raw vs. processed data, point-in-time (PIT) universe construction, zero look-ahead bias, and strict isolation between research/paper-trading and live broker execution.

```
indiquant/
├── configs/                 # Version-controlled YAML configs (platform, data, India costs, risk, strategies, paper)
├── docs/                    # Architecture, data provider assessment, Indian market constraints
├── src/indiquant/
│   ├── config.py            # Typed Pydantic configuration & environment-variable secret resolution
│   ├── logging_utils.py     # Structured JSON / console logging
│   ├── data/
│   │   ├── calendar.py      # Official NSE trading calendar & holiday schedule (no false missing-bar alerts)
│   │   ├── models.py        # Domain dataclasses/schemas
│   │   ├── storage.py       # Immutable Raw Parquet + Processed Parquet/DuckDB + SQLAlchemy Metadata DB
│   │   ├── security_master.py  # PIT security master (ISIN, symbol history, delistings, index membership, suspensions)
│   │   ├── corporate_actions.py # Splits, bonuses, dividends, rights, mergers/demergers/delistings (price-adj vs TRI)
│   │   ├── ingestion/       # Pluggable adapters (NSE UDiFF, Local Vendor Parquet/CSV, Yahoo w/ bias tag)
│   │   └── validation.py    # 12 automated quality checks + JSON/Markdown report + Investment-Grade approval gate
│   ├── features/            # PIT-safe rolling features (momentum, volatility, ATR, Donchian, ADV)
│   ├── costs/               # Exact NSE statutory (STT, Stamp, NSE uniform tx, SEBI, GST, DP) + slippage + futures/SLBM
│   ├── backtest/            # Event-driven engine (next-bar open execution, partial fills, corporate actions, margin)
│   ├── risk/                # Centralized RiskEngine (position/sector caps, vol target, DD halt, daily loss, corr, ADV)
│   ├── strategies/          # Strategy A (Momentum), Strategy B (Trend Following), Strategy C (Cointegration Stat Arb)
│   ├── analytics/           # Comprehensive performance metrics, Nifty 50/500 TRI & cash benchmarks, portfolio comparison
│   ├── optimization/        # Grid, Random, Bayesian (Optuna), Walk-Forward, Purged Time-Series CV, Stability analysis
│   ├── experiments/         # SQLite + JSON experiment registry (strategy/dataset/commit/cost/split reproducibility)
│   ├── paper_trading/       # Isolated daily paper trader (simulated fills, reconciliation, P&L ledger, alerts)
│   ├── reporting/           # Interactive Plotly HTML dashboard & Streamlit research app
│   └── cli.py               # Unified Typer CLI for every workflow stage
├── notebooks/               # Reproducible research workflow scripts
└── tests/                   # Comprehensive unit + integration pytest suite
```

## Milestones & Verification Gates

1. **Milestone 1 — Data Foundation:** Provider assessment, immutable raw + processed storage, PIT Security Master, Corporate Actions engine (price-adj vs TRI + manual-review flagging), NSE trading calendar, 12-check Validation Engine with hard investment-grade approval gate, automated tests.
2. **Milestone 2 — Momentum Baseline & Backtester:** Event-driven backtesting engine (zero look-ahead), exact Indian statutory cost & slippage models, centralized RiskEngine, Strategy A (12-1 Cross-Sectional Momentum + lookback variants), full performance analytics, HTML/Streamlit dashboards.
3. **Milestone 3 — Multi-Strategy Suite:** Strategy B (Time-Series Trend Following with MA/breakout/vol sizing/regime filter) and Strategy C (Cointegration Stat Arb with EG, ADF/KPSS, BH FDR, Fixed/Rolling/Kalman hedge ratios, Johansen multivariate test, cointegration breakdown monitor, and Theoretical vs. India Stock Futures/SLBM constraint comparison).
4. **Milestone 4 — Robustness, Portfolio Comparison & Paper Trading:** Parameter optimization framework (Grid, Random, Bayesian, Walk-Forward, Purged CV, Stability analysis with strict train/val/test isolation), multi-strategy portfolio comparison & vol-targeted combination, experiment tracking registry, and isolated Paper Trading runner.
