"""Orchestration: load once, fit (cached), run stages, write artifacts to outputs/<run.name>/."""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_mc.calibration.expected_returns import build_expected_returns
from portfolio_mc.config import print_config
from portfolio_mc.data.market import load_market_data
from portfolio_mc.integration.portfolio_adapter import check_sector_targets, last_prices, load_portfolio
from portfolio_mc.models.registry import build_model, enabled_models
from portfolio_mc.simulation.accounting import AccountingSpec, required_annual_return
from portfolio_mc.simulation.engine import simulate_portfolio

FIT_SECTIONS = ["data", "estimation", "portfolio", "factor_model", "tails", "models"]


def log(msg):
    print(msg, flush=True)


@dataclass
class Context:
    lc: object
    port: object
    data: object
    er: object
    out: Path
    code_hash: str

    @property
    def cfg(self):
        return self.lc.cfg


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def write_json(path, obj):
    Path(path).write_text(json.dumps(_jsonable(obj), indent=2, default=str))


def setup(lc, command: str) -> Context:
    print_config(lc, command)
    c = lc.cfg
    out = lc.resolve(c.run.output_dir) / c.run.name
    out.mkdir(parents=True, exist_ok=True)
    if c.run.synthetic_data:
        (out / "SYNTHETIC_DATA__NOT_REAL_RESULTS.txt").write_text(
            "This run used SYNTHETIC data. No number in this directory describes real markets.\n")
    port = load_portfolio(lc, last_prices(lc) if c.portfolio.holdings_file else None)
    data = load_market_data(lc, port.assets)
    er = build_expected_returns(lc, data, port.assets)
    log(f"portfolio: {len(port.assets)} risky assets + cash {port.cash_weight:.2%} ({port.source})")
    for n in data.notes:
        log(f"data note: {n}")
    log(f"expected returns: {er.source}; portfolio long-run expected annual return "
        f"{float(port.weights[:-1] @ er.annual):.2%} (risky sleeve, {er.convention})")
    sec = check_sector_targets(lc, port)
    if sec is not None:
        sec.to_csv(out / "sector_target_check.csv")
        bad = sec[~sec.within_tolerance]
        if len(bad):
            log(f"WARNING: {len(bad)} sector weight(s) differ from targets by more than "
                f"{c.portfolio.sector_target_tolerance:.1%}: see sector_target_check.csv")
    spec = AccountingSpec.from_config(c, port.weights)
    req = required_annual_return(c.simulation.initial_wealth, spec.contributions, c.simulation.target_wealth)
    write_json(out / "run_info.json", {
        "config": str(lc.path), "fingerprint": lc.fingerprint(), "overrides": getattr(lc, "overrides", {}),
        "synthetic": c.run.synthetic_data, "data_notes": data.notes, "portfolio_source": port.source,
        "expected_returns_source": er.source, "expected_returns_details": er.details,
        "required_constant_annual_return_to_hit_target": req,
        "total_contributed": c.simulation.initial_wealth + spec.contributions.sum(),
        "asof_month": str(data.last_month)})
    port.table().to_csv(out / "portfolio_weights_used.csv")
    er.table().to_csv(out / "expected_returns_used.csv")
    log(f"deterministic reference: a constant {req:.2%}/yr compound return reaches the target exactly")
    from portfolio_mc.provenance import math_source_hash
    return Context(lc, port, data, er, out, math_source_hash())


def _data_hash(data) -> str:
    h = hashlib.sha256()
    for df in (data.asset_monthly, data.factor_monthly, data.asset_daily, data.factor_daily):
        if df is not None:
            h.update(np.ascontiguousarray(np.nan_to_num(df.values, nan=-999.0)).tobytes())
            h.update(str(list(df.columns)).encode())
            h.update(str(list(df.index)).encode())
    return h.hexdigest()[:16]


def fit_models(ctx: Context, names=None, refit=False) -> dict:
    lc = ctx.lc
    names = names or enabled_models(lc)
    key = ctx.code_hash + ":" + lc.fingerprint(FIT_SECTIONS) + ":" + _data_hash(ctx.data) + ":" + json.dumps(
        {k: lc.raw["simulation"][k] for k in ("days_per_month", "burn_in_months", "drift_reconciliation",
                                             "drift_calibration_paths", "drift_calibration_months")})
    fdir = ctx.out / "fitted"
    fdir.mkdir(exist_ok=True)
    fitted, diags = {}, {}
    for n in names:
        path = fdir / f"{n}.pkl"
        if path.exists() and not refit:
            with open(path, "rb") as f:
                saved = pickle.load(f)
            if saved["key"] == key:
                fitted[n] = saved["model"]
                log(f"[fit] {n}: loaded cached fit ({path.name})")
            else:
                log(f"[fit] {n}: cached fit was made with a different config/data - refitting")
        if n not in fitted:
            t0 = time.time()
            m = build_model(lc, n).fit(ctx.data)
            m._resolve = None
            log(f"[fit] {n}: fitted in {time.time() - t0:.1f}s")
            with open(path, "wb") as f:
                pickle.dump({"key": key, "model": m}, f)
            fitted[n] = m
        diags[n] = fitted[n].diagnostics()
    write_json(ctx.out / "fit_diagnostics.json", diags)
    for n in names:
        if hasattr(fitted[n], "layer"):
            fitted[n].layer.summary().to_csv(fdir / f"{n}_asset_exposures.csv")
    return fitted


def compare(ctx: Context, fitted: dict, names=None, tag="compare") -> dict:
    names = names or list(fitted)
    results = {}
    rows = []
    for n in names:
        t0 = time.time()
        res = simulate_portfolio(fitted[n], ctx.lc, ctx.port.weights, ctx.er)
        for (mode, pol), r in res.items():
            results[(mode, pol, n)] = r
            rows.append({"model": n, "mode": mode, "policy": pol, **r.summary})
        a = res.get(("common_expected_returns", ctx.cfg.accounting.primary_policy))
        msg = f"P(target)={a.summary['p_target_at_horizon']:.2%} ±{1.96 * a.summary['mc_se']:.2%}" if a else ""
        log(f"[{tag}] {n:26s} {time.time() - t0:6.1f}s  {msg}")
    df = pd.DataFrame(rows)
    df.to_csv(ctx.out / f"{tag}_summary.csv", index=False)
    with open(ctx.out / f"{tag}_results.pkl", "wb") as f:
        pickle.dump(results, f)
    from portfolio_mc.provenance import stamp_stage
    stamp_stage(ctx, tag, [f"{tag}_summary.csv", f"{tag}_results.pkl"])
    return results
