"""Strategy C: Cointegration-Based Statistical Arbitrage.

Full econometric pipeline:
1. Candidate pair selection (optional same-sector constraint to reduce data-mining).
2. Engle-Granger cointegration testing (`statsmodels.tsa.stattools.coint`).
3. Multiple-hypothesis testing & false discovery control (Benjamini-Hochberg FDR).
4. Spread stationarity diagnostics (ADF test + KPSS test).
5. Hedge ratio estimation comparison:
   - `fixed_ols`: Formation-window OLS hedge ratio
   - `rolling_ols`: Rolling causal regression hedge ratio
   - `kalman`: Online 2-state Kalman Filter dynamic hedge ratio [alpha_t, beta_t]
6. Ornstein-Uhlenbeck mean-reversion half-life estimation.
7. Rolling Z-score entry/exit signals, stop-loss Z-score, max holding period.
8. Rolling cointegration breakdown monitoring (exits pair if spread loses cointegration).
9. Johansen multivariate cointegration extension (`run_johansen_basket_test`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from indiquant.strategies.base import BaseStrategy


@dataclass
class StatArbConfig:
    formation_window_days: int = 252
    min_observations: int = 180
    reselection_frequency_days: int = 63
    same_sector_only: bool = True
    eg_pvalue_threshold: float = 0.05
    fdr_alpha: float = 0.10
    adf_spread_pvalue_max: float = 0.05
    kpss_spread_pvalue_min: float = 0.05
    min_half_life_days: float = 2.0
    max_half_life_days: float = 45.0
    hedge_ratio_method: str = "kalman"      # "fixed_ols" | "rolling_ols" | "kalman"
    rolling_hedge_window: int = 60
    kalman_delta: float = 1e-4
    kalman_obs_cov: float = 1e-3
    zscore_window: int = 30
    entry_zscore: float = 2.0
    exit_zscore: float = 0.5
    stop_loss_zscore: float = 3.5
    max_holding_days: int = 30
    breakdown_check_window: int = 60
    breakdown_pvalue_threshold: float = 0.20
    max_active_pairs: int = 5
    capital_per_pair_weight: float = 0.20


@dataclass
class PairDiagnostics:
    stock_y: str
    stock_x: str
    sector: str
    eg_pvalue: float
    fdr_adjusted_pvalue: float
    adf_pvalue: float
    kpss_pvalue: float
    ols_alpha: float
    ols_beta: float
    half_life_days: float
    passed_all_checks: bool


@dataclass
class ActivePairState:
    diagnostics: PairDiagnostics
    position_dir: int = 0          # +1 = long spread (Long Y, Short beta*X), -1 = short spread, 0 = flat
    days_held: int = 0
    current_beta: float = 1.0
    kalman: KalmanHedgeFilter | None = None


class KalmanHedgeFilter:
    """Online causal 2-state Kalman Filter tracking y_t = alpha_t + beta_t * x_t + eps_t."""

    def __init__(
        self,
        initial_alpha: float = 0.0,
        initial_beta: float = 1.0,
        delta: float = 1e-4,
        obs_cov: float = 1e-3,
    ) -> None:
        self.theta = np.array([initial_alpha, initial_beta], dtype=float)
        self.P = np.eye(2, dtype=float) * 1.0
        self.Q = (delta / max(1.0 - delta, 1e-6)) * np.eye(2, dtype=float)
        self.R = float(obs_cov)

    def update(self, y: float, x: float) -> tuple[float, float, float]:
        """Update filter with new (y_t, x_t) and return (alpha_t, beta_t, innovation_spread)."""
        H = np.array([1.0, x], dtype=float)
        # Predict step
        P_pred = self.P + self.Q
        y_hat = float(H @ self.theta)
        innovation = float(y - y_hat)
        S = float(H @ P_pred @ H.T + self.R)
        K = (P_pred @ H) / max(S, 1e-12)
        # Update step
        self.theta = self.theta + K * innovation
        self.P = P_pred - np.outer(K, H) @ P_pred
        return float(self.theta[0]), float(self.theta[1]), innovation


def benjamini_hochberg_fdr(pvalues: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values for multiple hypothesis testing."""
    m = len(pvalues)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    qvals = [1.0] * m
    prev_q = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_idx]
        rank = rank_idx + 1
        q = min(prev_q, p * m / rank)
        qvals[orig_idx] = float(min(max(q, 0.0), 1.0))
        prev_q = qvals[orig_idx]
    return qvals


def estimate_ou_half_life(spread: pd.Series) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life in trading days."""
    s = spread.dropna().to_numpy(dtype=float)
    if len(s) < 20:
        return float("inf")
    lag = s[:-1]
    diff = np.diff(s)
    X = np.column_stack([np.ones_like(lag), lag])
    coef, _, _, _ = np.linalg.lstsq(X, diff, rcond=None)
    lam = float(coef[1])
    if lam >= -1e-6:
        return float("inf")
    return float(-np.log(2.0) / lam)


def estimate_ols_hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    df = pd.concat([y, x], axis=1).dropna()
    if len(df) < 10:
        return 0.0, 1.0
    yv = df.iloc[:, 0].to_numpy(dtype=float)
    xv = df.iloc[:, 1].to_numpy(dtype=float)
    X = np.column_stack([np.ones_like(xv), xv])
    coef, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
    return float(coef[0]), float(coef[1])


def run_johansen_basket_test(
    log_prices: pd.DataFrame,
    det_order: int = 0,
    k_ar_diff: int = 1,
) -> dict[str, Any]:
    """Multivariate Johansen cointegration test for a basket of 3+ stocks."""
    clean = log_prices.dropna()
    if clean.shape[1] < 2 or len(clean) < 60:
        return {"cointegrated": False, "rank": 0, "reason": "Insufficient data for Johansen test."}
    res = coint_johansen(clean.to_numpy(dtype=float), det_order=det_order, k_ar_diff=k_ar_diff)
    # Trace statistic vs 95% critical value (column index 1)
    trace_stats = res.lr1.tolist()
    crit_95 = res.cvt[:, 1].tolist()
    rank = int(sum(1 for t, c in zip(trace_stats, crit_95, strict=True) if t > c))
    weights = res.evec[:, 0].tolist() if rank > 0 else []
    # Normalize first eigenvector so gross absolute weights sum to 1
    if weights:
        s = sum(abs(w) for w in weights) or 1.0
        weights = [w / s for w in weights]
    return {
        "symbols": list(clean.columns),
        "cointegrated": rank > 0,
        "cointegration_rank": rank,
        "trace_stats": trace_stats,
        "critical_values_95": crit_95,
        "normalized_basket_weights": dict(zip(clean.columns, weights, strict=True)) if weights else {},
    }


def screen_cointegrated_pairs(
    prices: pd.DataFrame,
    candidates: list[str],
    config: StatArbConfig,
    sector_map: dict[str, str] | None = None,
) -> list[PairDiagnostics]:
    """Screen candidate pairs with Engle-Granger, BH FDR control, ADF, KPSS, and OU half-life."""
    window_px = prices[candidates].tail(config.formation_window_days)
    valid_cols = [c for c in candidates if window_px[c].dropna().shape[0] >= config.min_observations]
    if len(valid_cols) < 2:
        return []

    log_px = np.log(window_px[valid_cols].replace(0.0, np.nan))

    pair_list: list[tuple[str, str, str]] = []
    for a, b in combinations(sorted(valid_cols), 2):
        sec_a = (sector_map or {}).get(a, "ALL")
        sec_b = (sector_map or {}).get(b, "ALL")
        if config.same_sector_only and sector_map and sec_a != sec_b:
            continue
        pair_list.append((a, b, sec_a))

    if not pair_list:
        return []

    raw_results: list[dict[str, Any]] = []
    for y_sym, x_sym, sector in pair_list:
        pair_df = log_px[[y_sym, x_sym]].dropna()
        if len(pair_df) < config.min_observations:
            continue
        y_ser = pair_df[y_sym]
        x_ser = pair_df[x_sym]
        try:
            _, eg_pval, _ = coint(y_ser, x_ser)
        except Exception:
            continue
        if not np.isfinite(eg_pval):
            continue
        alpha, beta = estimate_ols_hedge_ratio(y_ser, x_ser)
        if beta <= 0.1 or beta >= 10.0:
            continue
        spread = y_ser - (alpha + beta * x_ser)
        half_life = estimate_ou_half_life(spread)

        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_pval = float(adfuller(spread.dropna(), maxlag=1)[1])
        except Exception:
            adf_pval = 1.0
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kpss_pval = float(kpss(spread.dropna(), regression="c", nlags="auto")[1])
        except Exception:
            kpss_pval = 0.0

        raw_results.append(
            {
                "stock_y": y_sym,
                "stock_x": x_sym,
                "sector": sector,
                "eg_pvalue": float(eg_pval),
                "adf_pvalue": adf_pval,
                "kpss_pvalue": kpss_pval,
                "ols_alpha": alpha,
                "ols_beta": beta,
                "half_life_days": half_life,
            }
        )

    if not raw_results:
        return []

    qvals = benjamini_hochberg_fdr([r["eg_pvalue"] for r in raw_results])
    diagnostics: list[PairDiagnostics] = []
    for r, q in zip(raw_results, qvals, strict=True):
        passed = (
            r["eg_pvalue"] <= config.eg_pvalue_threshold
            and q <= config.fdr_alpha
            and r["adf_pvalue"] <= config.adf_spread_pvalue_max
            and r["kpss_pvalue"] >= config.kpss_spread_pvalue_min
            and config.min_half_life_days <= r["half_life_days"] <= config.max_half_life_days
        )
        diagnostics.append(
            PairDiagnostics(
                stock_y=r["stock_y"],
                stock_x=r["stock_x"],
                sector=r["sector"],
                eg_pvalue=r["eg_pvalue"],
                fdr_adjusted_pvalue=q,
                adf_pvalue=r["adf_pvalue"],
                kpss_pvalue=r["kpss_pvalue"],
                ols_alpha=r["ols_alpha"],
                ols_beta=r["ols_beta"],
                half_life_days=r["half_life_days"],
                passed_all_checks=passed,
            )
        )

    diagnostics.sort(key=lambda d: (not d.passed_all_checks, d.fdr_adjusted_pvalue, d.half_life_days))
    return diagnostics


class CointegrationStatArbStrategy(BaseStrategy):
    """Cointegration-based pairs trading supporting fixed OLS, rolling OLS, and Kalman Filter."""

    name = "cointegration_stat_arb"
    version = "1.0.0"

    def __init__(self, config: StatArbConfig | None = None) -> None:
        self.config = config or StatArbConfig()
        self._days_since_reselect: int = 10_000
        self._active_pairs: dict[tuple[str, str], ActivePairState] = {}
        self.last_screening_diagnostics: list[PairDiagnostics] = []

    def reset(self) -> None:
        self._days_since_reselect = 10_000
        self._active_pairs = {}
        self.last_screening_diagnostics = []

    def get_parameters(self) -> dict[str, Any]:
        return asdict(self.config)

    def _refresh_pairs(
        self,
        prices: pd.DataFrame,
        pit_universe: list[str],
        sector_map: dict[str, str] | None,
    ) -> None:
        eligible = [s for s in pit_universe if s in prices.columns]
        diags = screen_cointegrated_pairs(prices, eligible, self.config, sector_map=sector_map)
        self.last_screening_diagnostics = diags
        passing = [d for d in diags if d.passed_all_checks][: self.config.max_active_pairs]

        new_active: dict[tuple[str, str], ActivePairState] = {}
        for d in passing:
            key = (d.stock_y, d.stock_x)
            if key in self._active_pairs:
                new_active[key] = self._active_pairs[key]
            else:
                kf = None
                if self.config.hedge_ratio_method == "kalman":
                    kf = KalmanHedgeFilter(
                        initial_alpha=d.ols_alpha,
                        initial_beta=d.ols_beta,
                        delta=self.config.kalman_delta,
                        obs_cov=self.config.kalman_obs_cov,
                    )
                    # Warm up Kalman filter strictly on past formation window
                    warm = np.log(prices[[d.stock_y, d.stock_x]].dropna().tail(self.config.zscore_window * 2))
                    for row in warm.itertuples(index=False):
                        kf.update(float(row[0]), float(row[1]))
                new_active[key] = ActivePairState(
                    diagnostics=d,
                    position_dir=0,
                    days_held=0,
                    current_beta=d.ols_beta,
                    kalman=kf,
                )
        self._active_pairs = new_active
        self._days_since_reselect = 0

    def generate_targets(
        self,
        as_of: date,
        prices: pd.DataFrame,
        pit_universe: list[str],
        highs: pd.DataFrame | None = None,
        lows: pd.DataFrame | None = None,
        adv_20d: pd.DataFrame | None = None,
        sector_map: dict[str, str] | None = None,
        benchmark: pd.Series | None = None,
        current_positions: dict[str, int] | None = None,
    ) -> dict[str, float] | None:
        cfg = self.config
        if len(prices) < cfg.formation_window_days:
            return None

        self._days_since_reselect += 1
        if self._days_since_reselect >= cfg.reselection_frequency_days:
            self._refresh_pairs(prices, pit_universe, sector_map)

        if not self._active_pairs:
            return {}

        targets: dict[str, float] = {}
        to_remove: list[tuple[str, str]] = []

        for key, state in self._active_pairs.items():
            y_sym, x_sym = key
            if y_sym not in prices.columns or x_sym not in prices.columns:
                to_remove.append(key)
                continue

            pair_px = prices[[y_sym, x_sym]].dropna()
            if len(pair_px) < max(cfg.zscore_window + 5, cfg.rolling_hedge_window + 5):
                continue

            log_y = np.log(pair_px[y_sym])
            log_x = np.log(pair_px[x_sym])

            # Compute hedge ratio & spread using configured estimator
            if cfg.hedge_ratio_method == "fixed_ols":
                alpha = state.diagnostics.ols_alpha
                beta = state.diagnostics.ols_beta
                spread_ser = log_y - (alpha + beta * log_x)
            elif cfg.hedge_ratio_method == "rolling_ols":
                sub_y = log_y.tail(cfg.rolling_hedge_window)
                sub_x = log_x.tail(cfg.rolling_hedge_window)
                alpha, beta = estimate_ols_hedge_ratio(sub_y, sub_x)
                spread_ser = log_y - (alpha + beta * log_x)
            else:  # kalman
                assert state.kalman is not None
                alpha, beta, _ = state.kalman.update(float(log_y.iloc[-1]), float(log_x.iloc[-1]))
                spread_ser = log_y - (alpha + beta * log_x)

            state.current_beta = float(np.clip(beta, 0.2, 5.0))
            recent_spread = spread_ser.tail(cfg.zscore_window)
            mu = float(recent_spread.mean())
            sd = float(recent_spread.std(ddof=1))
            if not np.isfinite(sd) or sd < 1e-8:
                continue
            zscore = float((recent_spread.iloc[-1] - mu) / sd)

            # Cointegration breakdown monitoring (every 10 bars when position active)
            coint_broken = False
            if state.position_dir != 0 and state.days_held > 0 and state.days_held % 10 == 0:
                chk_y = log_y.tail(cfg.breakdown_check_window)
                chk_x = log_x.tail(cfg.breakdown_check_window)
                if len(chk_y) >= 40:
                    try:
                        _, brk_pval, _ = coint(chk_y, chk_x)
                        if np.isfinite(brk_pval) and brk_pval > cfg.breakdown_pvalue_threshold:
                            coint_broken = True
                    except Exception:
                        pass

            # Entry / Exit / Stop-loss / Max Holding / Breakdown rules
            if state.position_dir == 0:
                if zscore <= -cfg.entry_zscore:
                    state.position_dir = 1   # Long spread: Long Y, Short X
                    state.days_held = 1
                elif zscore >= cfg.entry_zscore:
                    state.position_dir = -1  # Short spread: Short Y, Long X
                    state.days_held = 1
            else:
                state.days_held += 1
                mean_reverted = (
                    (state.position_dir == 1 and zscore >= -cfg.exit_zscore)
                    or (state.position_dir == -1 and zscore <= cfg.exit_zscore)
                )
                stop_hit = abs(zscore) >= cfg.stop_loss_zscore
                max_hold_hit = state.days_held >= cfg.max_holding_days

                if mean_reverted or stop_hit or max_hold_hit or coint_broken:
                    state.position_dir = 0
                    state.days_held = 0
                    if coint_broken:
                        to_remove.append(key)

            # Translate active pair direction into dollar-beta-neutral target weights
            if state.position_dir != 0:
                gross_pair = cfg.capital_per_pair_weight
                b_abs = abs(state.current_beta)
                w_y = gross_pair / (1.0 + b_abs)
                w_x = gross_pair * b_abs / (1.0 + b_abs)
                targets[y_sym] = targets.get(y_sym, 0.0) + state.position_dir * w_y
                targets[x_sym] = targets.get(x_sym, 0.0) - state.position_dir * w_x

        for k in to_remove:
            self._active_pairs.pop(k, None)

        return targets
