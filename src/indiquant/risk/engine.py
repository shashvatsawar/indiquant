"""Centralized Quantitative Risk Management Engine.

Enforces portfolio- and strategy-level risk limits:
- Maximum single-position size & minimum INR ticket size (DP-charge aware)
- Sector concentration limits
- Portfolio volatility targeting (historical realized vol scaling — never treated as a guarantee!)
- Maximum gross and net exposure & leverage limits
- Soft drawdown scaling & Hard drawdown emergency trading halt
- Daily loss limit halt
- Pairwise correlation monitoring & throttling
- Liquidity (ADV) limits
- Strategy-level & portfolio-level risk budgets
- Manual emergency kill-switch
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from indiquant.config import load_yaml


@dataclass
class RiskConfig:
    max_single_position_weight: float = 0.10
    min_position_value_inr: float = 15_000.0
    max_sector_weight: float = 0.30
    max_gross_exposure: float = 1.00
    max_net_exposure: float = 1.00
    min_net_exposure: float = 0.00
    max_leverage: float = 1.00
    vol_targeting_enabled: bool = True
    target_annual_volatility: float = 0.18
    vol_lookback_days: int = 63
    min_vol_scalar: float = 0.25
    max_vol_scalar: float = 1.00
    soft_drawdown_threshold: float = 0.15
    soft_drawdown_scale: float = 0.50
    hard_drawdown_halt: float = 0.30
    daily_loss_limit_pct: float = 0.04
    min_adv_20d_inr: float = 20_000_000.0
    max_order_pct_of_adv: float = 0.05
    max_pairwise_correlation: float = 0.85
    correlation_lookback_days: int = 63
    strategy_risk_budgets: dict[str, float] = field(
        default_factory=lambda: {"momentum": 0.45, "trend_following": 0.35, "stat_arb": 0.20}
    )
    manual_kill_switch: bool = False

    @classmethod
    def from_yaml(cls, path: Path) -> RiskConfig:
        raw = load_yaml(path)
        pos = raw.get("position_limits", {})
        exp = raw.get("exposure_limits", {})
        vol = raw.get("volatility_targeting", {})
        dd = raw.get("drawdown_controls", {})
        liq = raw.get("liquidity_and_correlation", {})
        halt = raw.get("emergency_halt", {})
        return cls(
            max_single_position_weight=float(pos.get("max_single_position_weight", 0.10)),
            min_position_value_inr=float(pos.get("min_position_value_inr", 15_000.0)),
            max_sector_weight=float(pos.get("max_sector_weight", 0.30)),
            max_gross_exposure=float(exp.get("max_gross_exposure", 1.00)),
            max_net_exposure=float(exp.get("max_net_exposure", 1.00)),
            min_net_exposure=float(exp.get("min_net_exposure", 0.00)),
            max_leverage=float(exp.get("max_leverage", 1.00)),
            vol_targeting_enabled=bool(vol.get("enabled", True)),
            target_annual_volatility=float(vol.get("target_annual_volatility", 0.18)),
            vol_lookback_days=int(vol.get("lookback_days", 63)),
            min_vol_scalar=float(vol.get("min_vol_scalar", 0.25)),
            max_vol_scalar=float(vol.get("max_vol_scalar", 1.00)),
            soft_drawdown_threshold=float(dd.get("soft_drawdown_threshold", 0.15)),
            soft_drawdown_scale=float(dd.get("soft_drawdown_scale", 0.50)),
            hard_drawdown_halt=float(dd.get("hard_drawdown_halt", 0.30)),
            daily_loss_limit_pct=float(dd.get("daily_loss_limit_pct", 0.04)),
            min_adv_20d_inr=float(liq.get("min_adv_20d_inr", 20_000_000.0)),
            max_order_pct_of_adv=float(liq.get("max_order_pct_of_adv", 0.05)),
            max_pairwise_correlation=float(liq.get("max_pairwise_correlation", 0.85)),
            correlation_lookback_days=int(liq.get("correlation_lookback_days", 63)),
            strategy_risk_budgets=dict(raw.get("strategy_risk_budgets", {})),
            manual_kill_switch=bool(halt.get("manual_kill_switch", False)),
        )


@dataclass
class RiskDecision:
    approved_weights: dict[str, float]
    halted: bool
    halt_reason: str | None
    vol_scalar: float
    drawdown_scalar: float
    breaches: list[str] = field(default_factory=list)


class RiskEngine:
    """Applies centralized risk governance to raw strategy target weights."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.peak_nav: float = 0.0
        self.emergency_halted: bool = False
        self.halt_reason: str | None = None

    def reset(self, initial_nav: float) -> None:
        self.peak_nav = initial_nav
        self.emergency_halted = False
        self.halt_reason = None

    def trigger_manual_halt(self, reason: str = "Manual emergency kill-switch activated") -> None:
        self.emergency_halted = True
        self.halt_reason = reason

    def evaluate_targets(
        self,
        target_weights: dict[str, float],
        current_nav: float,
        recent_portfolio_returns: pd.Series | None = None,
        sector_map: dict[str, str] | None = None,
        adv_map: dict[str, float] | None = None,
        returns_matrix: pd.DataFrame | None = None,
        allow_short: bool = False,
        strategy_budget_name: str | None = None,
    ) -> RiskDecision:
        """Transform raw strategy weights into risk-compliant portfolio target weights."""
        cfg = self.config
        breaches: list[str] = []

        if current_nav > self.peak_nav:
            self.peak_nav = current_nav

        # 1. Manual kill switch or already halted
        if cfg.manual_kill_switch or self.emergency_halted:
            reason = self.halt_reason or "Manual emergency kill-switch active"
            return RiskDecision(
                approved_weights={},
                halted=True,
                halt_reason=reason,
                vol_scalar=0.0,
                drawdown_scalar=0.0,
                breaches=[reason],
            )

        # 2. Hard drawdown circuit breaker
        current_dd = (self.peak_nav - current_nav) / self.peak_nav if self.peak_nav > 0 else 0.0
        if current_dd >= cfg.hard_drawdown_halt:
            self.emergency_halted = True
            self.halt_reason = (
                f"Hard drawdown halt triggered: current DD {current_dd:.2%} >= {cfg.hard_drawdown_halt:.2%}"
            )
            return RiskDecision(
                approved_weights={},
                halted=True,
                halt_reason=self.halt_reason,
                vol_scalar=0.0,
                drawdown_scalar=0.0,
                breaches=[self.halt_reason],
            )

        # 3. Daily loss limit check (blocks new risk expansion)
        if recent_portfolio_returns is not None and len(recent_portfolio_returns) > 0:
            last_ret = float(recent_portfolio_returns.iloc[-1])
            if np.isfinite(last_ret) and last_ret <= -cfg.daily_loss_limit_pct:
                msg = f"Daily loss limit breached ({last_ret:.2%} <= -{cfg.daily_loss_limit_pct:.2%}); flattening risk."
                return RiskDecision(
                    approved_weights={},
                    halted=True,
                    halt_reason=msg,
                    vol_scalar=0.0,
                    drawdown_scalar=0.0,
                    breaches=[msg],
                )

        # 4. Copy & enforce short-selling rule
        weights: dict[str, float] = {}
        for sec, w in target_weights.items():
            if not np.isfinite(w) or abs(w) < 1e-6:
                continue
            if w < 0 and not allow_short:
                breaches.append(f"Blocked overnight cash short on {sec} (allow_short=False).")
                continue
            weights[sec] = float(w)

        # 5. Liquidity filter (ADV floor & max order pct of ADV)
        if adv_map is not None:
            filtered: dict[str, float] = {}
            for sec, w in weights.items():
                adv = adv_map.get(sec, 0.0)
                if adv < cfg.min_adv_20d_inr:
                    breaches.append(f"Removed illiquid {sec}: ADV ₹{adv:,.0f} < ₹{cfg.min_adv_20d_inr:,.0f}")
                    continue
                max_liq_weight = (cfg.max_order_pct_of_adv * adv) / max(current_nav, 1.0)
                if abs(w) > max_liq_weight:
                    breaches.append(f"Capped {sec} weight to {max_liq_weight:.2%} by ADV limit.")
                    w = float(np.sign(w) * max_liq_weight)
                filtered[sec] = w
            weights = filtered

        # 6. Pairwise correlation guard (prune secondary highly correlated positions)
        if returns_matrix is not None and len(weights) >= 2:
            active_cols = [c for c in weights if c in returns_matrix.columns]
            if len(active_cols) >= 2:
                recent_mat = returns_matrix[active_cols].tail(cfg.correlation_lookback_days).dropna(how="all")
                if len(recent_mat) >= 20:
                    corr = recent_mat.corr()
                    # Keep higher absolute weight when pair exceeds threshold
                    ordered = sorted(active_cols, key=lambda s: abs(weights[s]), reverse=True)
                    kept: list[str] = []
                    for sec in ordered:
                        too_corr = False
                        for k in kept:
                            c_val = corr.loc[sec, k] if (sec in corr.index and k in corr.columns) else 0.0
                            if np.isfinite(c_val) and c_val > cfg.max_pairwise_correlation and np.sign(weights[sec]) == np.sign(weights[k]):
                                breaches.append(
                                    f"Scaled down {sec} by 50% due to high correlation ({c_val:.2f}) with {k}."
                                )
                                weights[sec] *= 0.5
                                too_corr = True
                                break
                        if not too_corr:
                            kept.append(sec)

        # 7. Single-position limit
        for sec in list(weights.keys()):
            w = weights[sec]
            if abs(w) > cfg.max_single_position_weight:
                breaches.append(
                    f"Capped {sec} from {w:.2%} to ±{cfg.max_single_position_weight:.2%}."
                )
                weights[sec] = float(np.sign(w) * cfg.max_single_position_weight)

        # 8. Sector concentration limit
        if sector_map is not None and weights:
            sector_totals: dict[str, float] = {}
            for sec, w in weights.items():
                sector = sector_map.get(sec, "UNKNOWN")
                sector_totals[sector] = sector_totals.get(sector, 0.0) + abs(w)
            for sector, total_w in sector_totals.items():
                if total_w > cfg.max_sector_weight:
                    scale = cfg.max_sector_weight / total_w
                    breaches.append(
                        f"Sector '{sector}' scaled from {total_w:.2%} to {cfg.max_sector_weight:.2%}."
                    )
                    for sec in list(weights.keys()):
                        if sector_map.get(sec, "UNKNOWN") == sector:
                            weights[sec] *= scale

        # 9. Strategy-level risk budget scaling (if invoked in multi-strategy mode)
        if strategy_budget_name and strategy_budget_name in cfg.strategy_risk_budgets:
            budget = cfg.strategy_risk_budgets[strategy_budget_name]
            gross = sum(abs(w) for w in weights.values())
            if gross > budget and gross > 0:
                s = budget / gross
                weights = {k: v * s for k, v in weights.items()}

        # 10. Portfolio volatility targeting (informational scaling, NOT a loss guarantee)
        vol_scalar = 1.0
        if (
            cfg.vol_targeting_enabled
            and recent_portfolio_returns is not None
            and len(recent_portfolio_returns) >= max(20, cfg.vol_lookback_days // 2)
        ):
            realized_vol = float(
                recent_portfolio_returns.tail(cfg.vol_lookback_days).std() * np.sqrt(252)
            )
            if np.isfinite(realized_vol) and realized_vol > 1e-4:
                raw_scalar = cfg.target_annual_volatility / realized_vol
                vol_scalar = float(np.clip(raw_scalar, cfg.min_vol_scalar, cfg.max_vol_scalar))
                if vol_scalar < 0.999:
                    weights = {k: v * vol_scalar for k, v in weights.items()}

        # 11. Soft drawdown de-risking
        dd_scalar = 1.0
        if current_dd >= cfg.soft_drawdown_threshold:
            dd_scalar = cfg.soft_drawdown_scale
            breaches.append(
                f"Soft drawdown throttle active ({current_dd:.2%} >= {cfg.soft_drawdown_threshold:.2%}): scaling exposure by {dd_scalar:.0%}."
            )
            weights = {k: v * dd_scalar for k, v in weights.items()}

        # 12. Gross exposure, leverage & net exposure limits
        gross_limit = min(cfg.max_gross_exposure, cfg.max_leverage)
        gross = sum(abs(w) for w in weights.values())
        if gross > gross_limit and gross > 0:
            scale = gross_limit / gross
            breaches.append(f"Gross exposure scaled from {gross:.2f}x to {gross_limit:.2f}x.")
            weights = {k: v * scale for k, v in weights.items()}

        net = sum(weights.values())
        if net > cfg.max_net_exposure and net > 0:
            scale = cfg.max_net_exposure / net
            breaches.append(f"Net exposure capped from {net:.2f}x to {cfg.max_net_exposure:.2f}x.")
            weights = {k: v * scale for k, v in weights.items()}
        elif net < cfg.min_net_exposure and net < 0:
            # Reduce shorts proportionally
            short_sum = sum(abs(w) for w in weights.values() if w < 0)
            long_sum = sum(w for w in weights.values() if w > 0)
            max_short = long_sum - cfg.min_net_exposure
            if short_sum > 0 and max_short >= 0:
                s_scale = max_short / short_sum
                weights = {k: (v * s_scale if v < 0 else v) for k, v in weights.items()}
                breaches.append(f"Net short exposure floored to {cfg.min_net_exposure:.2f}x.")

        # 13. Minimum position INR ticket filter (prevents DP-charge drag on micro positions)
        if current_nav > 0 and cfg.min_position_value_inr > 0:
            min_w = cfg.min_position_value_inr / current_nav
            weights = {k: v for k, v in weights.items() if abs(v) >= min_w}

        return RiskDecision(
            approved_weights=weights,
            halted=False,
            halt_reason=None,
            vol_scalar=vol_scalar,
            drawdown_scalar=dd_scalar,
            breaches=breaches,
        )
