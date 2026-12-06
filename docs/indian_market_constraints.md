# Indian Equity Market Execution & Regulatory Constraints (NSE)

This document details the real-world microstructure, statutory cost, and SEBI regulatory constraints modeled by IndiQuant so that theoretical academic signals are never confused with realistically executable Indian-market strategies.

## 1. Statutory & Brokerage Cost Model (NSE)

All costs are configured in [costs_india.yaml](file:///Users/shashvatjain/Projects/indiquant/configs/costs_india.yaml) and computed explicitly per trade leg:

| Component | Equity Delivery (Cash) | Equity Intraday | Single-Stock Futures | SLBM (Borrowing) |
| :--- | :--- | :--- | :--- | :--- |
| **STT** | 0.10% on Buy & Sell | 0.025% on Sell | 0.05% on Sell | N/A |
| **Stamp Duty** | 0.015% on Buy | 0.003% on Buy | 0.002% on Buy | N/A |
| **NSE Uniform Tx Charge** | 0.00297% (both sides) | 0.00297% (both sides) | 0.00173% (both sides) | N/A |
| **SEBI Turnover Fee** | 0.0001% (both sides) | 0.0001% (both sides) | 0.0001% (both sides) | N/A |
| **GST (18%)** | 18% on Brokerage + NSE + SEBI | 18% on Brokerage + NSE + SEBI | 18% on Brokerage + NSE + SEBI | 18% on Processing Fee |
| **DP Charges** | ₹15.93 per ISIN sold | ₹0 | ₹0 | ₹15.93 per debit |
| **Brokerage (Discount)** | ₹0 (configurable) | min(0.03%, ₹20) | min(0.03%, ₹20) | 20% of borrow fee |

**Key quantitative impact on ₹10,00,000 capital:**
- Round-trip equity delivery statutory cost alone is **~22.2 bps + ₹15.93 DP charge** before slippage!
- On a small position of ₹20,000, the ₹15.93 DP charge alone adds ~8 bps; hence our risk engine enforces `min_position_value_inr: 15000` and momentum uses a turnover buffer rank to prevent unnecessary churn.

## 2. Short-Selling & Capital Constraints for Statistical Arbitrage

**Indian cash equities DO NOT permit unrestricted overnight short selling.**

To hold a short equity position overnight on NSE, only two legal mechanisms exist:

### Mechanism A: Single-Stock Futures (NSE F&O)
- **Universe restriction:** Only ~180–220 SEBI-approved F&O stocks have stock futures (excludes most mid/small caps).
- **SEBI Minimum Contract Value Rule:** Single-stock futures lot sizes are calibrated to a **₹15 lakh – ₹20 lakh** minimum notional contract value per lot.
- **Implication for ₹10,00,000 capital:**
  - A single market-neutral pair (1 lot Long Stock A + 1 lot Short Stock B) carries **₹30L–₹40L gross notional exposure** (3x–4x gross leverage).
  - Required SPAN + Exposure margin (~20–25% of notional) is **₹6L–₹9L for ONE single pair**, leaving negligible MTM drawdown buffer and making multi-pair diversification impossible at ₹10L capital.
  - Additionally, near-month contracts expire monthly (requiring 12 rollovers/year with bid-ask spread and rollover basis risk).

### Mechanism B: Securities Lending & Borrowing Mechanism (SLBM)
- Covers a limited subset of liquid stocks with sporadic order-book depth.
- Borrow fees are auction-determined and can spike sharply during crowded shorts (typically 5%–20%+ annualized, plus 20% intermediary fee + 18% GST + DP charges + 0.1% cash delivery STT on both legs).
- Fixed monthly settlement series (1st Thursday expiry) introduce recall/rollover risk.

### Platform Design Decision
IndiQuant explicitly separates execution regimes in the backtester and reports:
1. `india_cash_long_only`: Realistic, fully executable at ₹10,00,000 capital (Strategies A & B).
2. `india_stock_futures`: Enforces F&O eligibility, integer lot sizing (₹15L–20L/lot), SPAN+ELM margin checks, and monthly expiry rollover costs. **At ₹10L capital, this mode realistically rejects/flags under-capitalized multi-pair allocations** and lets researchers estimate the minimum viable capital (typically ₹50L–₹1.5Cr+) for an executable Indian stock-futures stat-arb book.
3. `theoretical_long_short`: Unconstrained fractional L/S research mode (clearly labeled as **THEORETICAL / NOT DIRECTLY EXECUTABLE IN INDIAN CASH AT ₹10L**) used strictly to evaluate raw alpha of Strategy C before applying Indian F&O/SLBM constraints.
