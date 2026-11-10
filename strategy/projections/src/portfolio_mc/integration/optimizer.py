"""Optional constrained optimizer using monthly simple-return moments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from portfolio_mc.calibration.expected_returns import ledoit_wolf_cov


def optimize_weights(mu, S, objective, risk_aversion, max_w, rf=0.0, sector=None, bounds=None):
    n = len(mu)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if sector is not None and bounds is not None:
        for sec, (lo, hi) in bounds.items():
            m = (sector == sec).values.astype(float)
            cons.append({"type": "ineq", "fun": lambda w, m=m, lo=lo: m @ w - lo})
            cons.append({"type": "ineq", "fun": lambda w, m=m, hi=hi: hi - m @ w})
    if objective == "min_variance":
        f = lambda w: w @ S @ w  # noqa: E731
    elif objective == "mean_variance":
        f = lambda w: -(w @ mu - 0.5 * risk_aversion * w @ S @ w)  # noqa: E731
    else:
        f = lambda w: -(w @ mu - rf) / np.sqrt(w @ S @ w)  # noqa: E731
    if n * max_w < 1 - 1e-12:
        raise ValueError(f"max_weight {max_w} x {n} assets cannot reach 100%")
    res = minimize(f, np.full(n, 1.0 / n), method="SLSQP", bounds=[(0.0, max_w)] * n, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"optimizer failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def run_optimizer(ctx):
    c = ctx.cfg.optimizer
    if not c.enabled:
        raise SystemExit("optimizer.enabled is false - weights come from your own pipeline")
    panel = ctx.data.common_asset_window(ctx.cfg.estimation.min_common_months)[ctx.port.assets]
    S, _ = ledoit_wolf_cov(panel.values)
    mu = ctx.er.monthly_gross - 1.0
    rf = (1 + ctx.cfg.portfolio.cash_annual_return) ** (1 / 12) - 1
    bounds = None
    if c.sector_bounds_file:
        b = pd.read_csv(ctx.lc.resolve(c.sector_bounds_file))
        bounds = {r.sector: (r.low, r.high) for r in b.itertuples()}
    w = optimize_weights(mu, S, c.objective, c.risk_aversion, c.max_weight, rf, ctx.port.sectors, bounds)
    out = pd.DataFrame({"ticker": ctx.port.assets, "weight": w})
    if ctx.port.sectors is not None:
        out["sector"] = ctx.port.sectors.values
    p = ctx.lc.resolve(c.output_weights_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    print(out.sort_values("weight", ascending=False).head(15).to_string(index=False))
    print(f"wrote {p} - point portfolio.weights_file at it to evaluate these weights")
