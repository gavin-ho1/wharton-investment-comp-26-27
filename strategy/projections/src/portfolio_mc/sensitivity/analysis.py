"""Sensitivity analyses (all in Mode A, primary rebalancing policy, common random numbers)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from portfolio_mc.models.registry import build_model
from portfolio_mc.models.regime_switching_t import RegimeSwitchingTFactorModel
from portfolio_mc.simulation.engine import simulate_portfolio

MODE = "common_expected_returns"


def _p(model, lc, port, er, n, policy=None, **kw):
    policy = policy or lc.cfg.accounting.primary_policy
    r = simulate_portfolio(model, lc, port.weights, er, n_paths=n, modes=[MODE], policies=[policy],
                           keep_examples=False, **kw)[(MODE, policy)].summary
    return {"p_target": r["p_target_at_horizon"], "mc_se": r["mc_se"], "median_terminal": r["median_terminal"],
            "p5_terminal": r["p5_terminal"], "p50_max_drawdown": r["p50_max_drawdown"],
            "portfolio_expected_return_stationary": r["stationary_expected_annual_return_portfolio"]}


def run_sensitivity(lc, data, port, er, fitted: dict, log=print) -> dict[str, pd.DataFrame]:
    c = lc.cfg
    s = c.sensitivity
    n = s.n_paths
    out = {}
    prim = fitted[c.primary_model]
    rows = []
    for name in s.return_shift_models:
        for sh in s.expected_return_shifts_annual:
            rows.append({"model": name, "shift_annual": sh, **_p(fitted[name], lc, port, er, n, extra_shift_annual=sh)})
    out["expected_returns"] = pd.DataFrame(rows)
    log("[sensitivity] expected-return shifts done")

    if isinstance(prim, RegimeSwitchingTFactorModel):
        out["nu"] = pd.DataFrame([{"nu": v, **_p(prim.with_nu(v), lc, port, er, n)} for v in s.nu_grid]
                                 + [{"nu": "estimated " + "/".join(f"{x:.1f}" for x in prim.nu),
                                     **_p(prim, lc, port, er, n)}])
        log("[sensitivity] nu done")
        if prim.P.shape[0] == 2:
            rows = []
            for p01 in s.stress_entry_prob_grid:
                for p11 in s.stress_persistence_grid:
                    P = np.array([[1 - p01, p01], [1 - p11, p11]])
                    m = prim.with_transition(P)
                    rows.append({"p_calm_to_stress": p01, "p_stress_to_stress": p11,
                                 "stress_duration_months": 1 / (1 - p11),
                                 "stationary_stress_share": p01 / (p01 + 1 - p11), **_p(m, lc, port, er, n)})
            rows.append({"p_calm_to_stress": float(prim.P[0, 1]), "p_stress_to_stress": float(prim.P[1, 1]),
                         "stress_duration_months": float(1 / (1 - prim.P[1, 1])),
                         "stationary_stress_share": float(prim.P[0, 1] / (prim.P[0, 1] + prim.P[1, 0])),
                         "estimated": True, **_p(prim, lc, port, er, n)})
            out["crisis"] = pd.DataFrame(rows)
            log("[sensitivity] crisis probability/persistence done")
        out["truncation"] = pd.DataFrame([{"max_shock_sd": v, **_p(prim.with_max_shock_sd(v), lc, port, er, n)}
                                          for v in s.truncation_grid])
        log("[sensitivity] truncation done")

    rows = []
    asof = data.last_month
    for yrs in s.estimation_windows_years:
        start = asof - (12 * yrs - 1)
        try:
            m = build_model(lc, c.primary_model).fit(data.window(start))
            d = m.get_parameters()
            rows.append({"window_years": yrs, "start": str(start), **_p(m, lc, port, er, n),
                         **{f"param_{k}": v for k, v in d.items()}})
        except Exception as e:
            rows.append({"window_years": yrs, "start": str(start), "error": f"{type(e).__name__}: {e}"})
    rows.append({"window_years": "full", "start": str(data.factor_monthly.index.min()), **_p(prim, lc, port, er, n),
                 **{f"param_{k}": v for k, v in prim.get_parameters().items()}})
    out["estimation_window"] = pd.DataFrame(rows)
    log("[sensitivity] estimation window done")

    if s.bootstrap_model is not None:
        bm = fitted[s.bootstrap_model]
        rows = []
        for L in s.bootstrap_block_grid:
            m = bm.copy()
            m.params = dict(m.params, mean_block_months=float(L))
            rows.append({"mean_block_months": L, **_p(m, lc, port, er, n)})
        out["block_length"] = pd.DataFrame(rows)

    rows = []
    for name in s.rebalancing_models:
        for pol in ("buy_and_hold", "monthly", "quarterly", "annual"):
            rows.append({"model": name, "policy": pol, **_p(fitted[name], lc, port, er, n, policy=pol)})
    out["rebalancing"] = pd.DataFrame(rows)

    rows = []
    for method in ("lognormal_moment", "arithmetic"):
        m = prim.copy()
        m.common = replace(m.common, drift_reconciliation=method)
        rows.append({"drift_reconciliation": method, **_p(m, lc, port, er, n)})
    out["reconciliation"] = pd.DataFrame(rows)
    log("[sensitivity] done")
    return out
