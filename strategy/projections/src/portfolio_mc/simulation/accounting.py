"""Apply returns, costs, end-of-month contributions and rebalancing in that order."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REBAL_EVERY = {"buy_and_hold": None, "monthly": 1, "quarterly": 3, "annual": 12}


@dataclass
class AccountingSpec:
    weights: np.ndarray          # (N + 1,) target weights; last entry = cash
    initial_wealth: float
    contributions: np.ndarray    # (T + 1,) contribution at end of month t (index 0 unused)
    cash_monthly_gross: float
    tc: float                    # proportional cost per unit traded (bps / 1e4)
    fee_monthly: float
    contribution_allocation: str
    charge_initial_cost: bool

    @classmethod
    def from_config(cls, cfg, weights: np.ndarray) -> "AccountingSpec":
        s, a = cfg.simulation, cfg.accounting
        T = s.horizon_months
        c = np.zeros(T + 1)
        for item in s.contributions:
            c[item["month"]] += item["amount"]
        if c[0] != 0:
            raise ValueError("a contribution at month 0 is part of initial_wealth; set it there")
        return cls(weights=np.asarray(weights, float), initial_wealth=s.initial_wealth, contributions=c,
                   cash_monthly_gross=(1.0 + cfg.portfolio.cash_annual_return) ** (1 / 12),
                   tc=a.transaction_cost_bps / 1e4, fee_monthly=1.0 - (1.0 - a.annual_fee) ** (1 / 12),
                   contribution_allocation=a.contribution_allocation,
                   charge_initial_cost=a.charge_initial_purchase_cost)


@dataclass
class AccountingResult:
    wealth: np.ndarray       # (P, T + 1)
    twr: np.ndarray          # (P, T) monthly time-weighted returns
    costs: np.ndarray        # (P,) total transaction costs paid
    turnover: np.ndarray     # (P,) total traded notional / average wealth


def _rebalance(H, w, tc):
    V = H.sum(axis=1)
    if tc == 0.0:
        return w[None, :] * V[:, None], np.zeros(len(V)), np.abs(w[None, :] * V[:, None] - H).sum(axis=1)
    Vp = V.copy()
    for _ in range(50):
        traded = np.abs(w[None, :] * Vp[:, None] - H).sum(axis=1)
        new = V - tc * traded
        if np.max(np.abs(new - Vp)) < 1e-9 * max(1.0, V.max()):
            Vp = new
            break
        Vp = new
    traded = np.abs(w[None, :] * Vp[:, None] - H).sum(axis=1)
    return w[None, :] * Vp[:, None], V - Vp, traded


def run_accounting(asset_gross: np.ndarray, spec: AccountingSpec, policy: str) -> AccountingResult:
    """asset_gross: (P, T, N) monthly gross returns of the risky assets."""
    P, T, N = asset_gross.shape
    w = spec.weights
    if len(w) != N + 1:
        raise ValueError(f"weights must have N + 1 = {N + 1} entries (last = cash), got {len(w)}")
    if np.any(w < -1e-12) or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("weights must be long-only and sum to one")
    every = REBAL_EVERY[policy]
    tc = spec.tc
    V0 = spec.initial_wealth
    invest0 = V0 / (1.0 + tc) if spec.charge_initial_cost else V0
    H = np.tile(w * invest0, (P, 1))
    costs = np.full(P, V0 - invest0)
    traded_total = np.full(P, invest0)
    wealth = np.empty((P, T + 1))
    wealth[:, 0] = H.sum(axis=1)
    twr = np.empty((P, T))
    cash_g = spec.cash_monthly_gross
    for t in range(1, T + 1):
        Vprev = wealth[:, t - 1]
        H[:, :N] *= asset_gross[:, t - 1, :]
        H[:, N] *= cash_g
        if spec.fee_monthly:
            H *= (1.0 - spec.fee_monthly)
        C = spec.contributions[t]
        if C:
            net = C / (1.0 + tc)
            if spec.contribution_allocation == "target_weights":
                H += w[None, :] * net
            else:
                cur = H / H.sum(axis=1, keepdims=True)
                H += cur * net
            costs += C - net
            traded_total += net
        if every is not None and t % every == 0 and t < T:
            H, cost, traded = _rebalance(H, w, tc)
            costs += cost
            traded_total += traded
        wealth[:, t] = H.sum(axis=1)
        twr[:, t - 1] = (wealth[:, t] - C) / Vprev - 1.0
    return AccountingResult(wealth=wealth, twr=twr, costs=costs,
                            turnover=traded_total / wealth.mean(axis=1))


def max_drawdown(twr: np.ndarray) -> np.ndarray:
    """Maximum peak-to-trough decline of the time-weighted index (P,)."""
    idx = np.concatenate([np.ones((twr.shape[0], 1)), np.cumprod(1.0 + twr, axis=1)], axis=1)
    peak = np.maximum.accumulate(idx, axis=1)
    return (1.0 - idx / peak).max(axis=1)


def required_annual_return(initial: float, contributions: np.ndarray, target: float) -> float:
    """Constant annual compound return that reaches ``target`` exactly at the horizon,
    given the contribution schedule (deterministic reference point)."""
    from scipy.optimize import brentq
    T = len(contributions) - 1

    def f(r):
        g = (1 + r) ** (1 / 12)
        v = initial * g ** T
        for t in range(1, T + 1):
            v += contributions[t] * g ** (T - t)
        return v - target
    return float(brentq(f, -0.99, 5.0))
