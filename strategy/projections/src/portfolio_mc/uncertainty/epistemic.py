"""Refit on bootstrap samples to estimate parameter uncertainty around forecasts."""
from __future__ import annotations

import time
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd

from portfolio_mc.models.registry import build_model
from portfolio_mc.simulation.engine import model_rng, simulate_portfolio


def stationary_bootstrap_indices(T: int, L: float, rng) -> np.ndarray:
    idx = np.empty(T, dtype=np.int64)
    idx[0] = rng.integers(0, T)
    for t in range(1, T):
        idx[t] = rng.integers(0, T) if rng.random() < 1.0 / L else (idx[t - 1] + 1) % T
    return idx


def stratified_indices(data, L: float, rng) -> np.ndarray:
    """Stationary block bootstrap done separately within (a) months where EVERY asset has a
    return and (b) all other factor months, concatenated (b then a).
    """
    months = data.factor_monthly.index
    complete = data.asset_monthly.reindex(months).notna().all(axis=1).values
    parts = []
    for mask in (~complete, complete):
        pos = np.flatnonzero(mask)
        if len(pos):
            parts.append(pos[stationary_bootstrap_indices(len(pos), L, rng)])
    return np.concatenate(parts)


_WORKER_STATE = None
_THREAD_LIMIT = None


def _init_worker(config_path, overrides, data, port, er, base):
    from portfolio_mc.config import load_config
    from threadpoolctl import threadpool_limits
    global _WORKER_STATE, _THREAD_LIMIT
    _THREAD_LIMIT = threadpool_limits(limits=1)
    _WORKER_STATE = (load_config(config_path, overrides), data, port, er, base)


def _worker_draw(b):
    return _parameter_draw(*_WORKER_STATE, b)


def _parameter_draw(lc, data, port, er, base, b):
    c, u = lc.cfg, lc.cfg.uncertainty
    name = base.name
    rng = model_rng(c.run.random_seed, f"unc:{name}", b)
    model = base
    if "model_parameters" in u.layers:
        idx = stratified_indices(data, u.bootstrap_mean_block_months, rng)
        try:
            model = build_model(lc, name).fit(data.resample_months(idx))
            model.condition(data)
        except Exception as e:
            return b, None, f"{type(e).__name__}: {e}"
    er_b = er
    if "expected_returns" in u.layers:
        if er.mean_cov is None:
            raise ValueError("uncertainty layer 'expected_returns' needs a mean covariance")
        mu = rng.multivariate_normal(er.monthly_gross - 1.0, er.mean_cov)
        er_b = replace(er, monthly_gross=np.maximum(1.0 + mu, 1e-3))
    result = simulate_portfolio(model, lc, port.weights, er_b, n_paths=u.n_inner_paths,
                               modes=["common_expected_returns"], policies=[c.accounting.primary_policy],
                               seed=c.run.random_seed + 1000 + b, keep_examples=False)
    summary = result[("common_expected_returns", c.accounting.primary_policy)].summary
    port_er = float(np.power(port.weights[:-1] @ er_b.monthly_gross + port.cash_weight *
                             (1 + c.portfolio.cash_annual_return) ** (1 / 12), 12.0)) - 1
    return b, {"model": name, "draw": b, "p_target": summary["p_target_at_horizon"],
               "median_terminal": summary["median_terminal"], "p5_terminal": summary["p5_terminal"],
               "portfolio_expected_return_draw": port_er}, None


def run_uncertainty(lc, data, port, er, fitted: dict, log=print) -> dict:
    c = lc.cfg
    u = c.uncertainty
    policy = c.accounting.primary_policy
    rows, summ = [], []
    for name in u.models:
        t0 = time.time()
        base = fitted[name]
        failures = 0
        if u.workers == 1:
            results = [_parameter_draw(lc, data, port, er, base, b) for b in range(u.n_outer)]
        else:
            results = []
            log(f"[uncertainty] {name}: {u.n_outer} draws on {u.workers} workers (one BLAS thread each)")
            worker_base = copy.copy(base)
            worker_base._resolve = None  # registry path resolver is a local lambda; fit is complete
            with ProcessPoolExecutor(max_workers=u.workers, mp_context=mp.get_context("spawn"),
                                     initializer=_init_worker,
                                     initargs=(str(lc.path), lc.overrides, data, port, er, worker_base)) as pool:
                futures = [pool.submit(_worker_draw, b) for b in range(u.n_outer)]
                for future in as_completed(futures):
                    results.append(future.result())
                    log(f"[uncertainty] {name}: {len(results)}/{u.n_outer} draws completed")
        for b, row, error in sorted(results):
            if error is not None:
                failures += 1
                log(f"[uncertainty] {name} draw {b}: refit failed ({error})")
            else:
                rows.append(row)
        d = pd.DataFrame([r for r in rows if r["model"] == name])
        n = u.n_inner_paths
        if len(d) == 0:
            summ.append({"model": name, "draws_ok": 0, "refit_failures": failures})
            continue
        p = d["p_target"].values
        mc_var = float(np.mean(p * (1 - p) / n))
        tot = float(p.var(ddof=1)) if len(p) > 1 else 0.0
        summ.append({"model": name, "layers": "+".join(u.layers), "draws_ok": len(d), "refit_failures": failures,
                     "p_target_mean_over_parameters": float(p.mean()),
                     "p_target_q05": float(np.quantile(p, 0.05)), "p_target_q25": float(np.quantile(p, 0.25)),
                     "p_target_q50": float(np.quantile(p, 0.50)), "p_target_q75": float(np.quantile(p, 0.75)),
                     "p_target_q95": float(np.quantile(p, 0.95)),
                     "total_sd": float(np.sqrt(tot)), "inner_mc_sd": float(np.sqrt(mc_var)),
                     "epistemic_sd": float(np.sqrt(max(tot - mc_var, 0.0))),
                     "median_terminal_q05": float(d["median_terminal"].quantile(0.05)),
                     "median_terminal_q95": float(d["median_terminal"].quantile(0.95)),
                     "portfolio_er_q05": float(d["portfolio_expected_return_draw"].quantile(0.05)),
                     "portfolio_er_q95": float(d["portfolio_expected_return_draw"].quantile(0.95)),
                     "n_inner_paths": n})
        log(f"[uncertainty] {name:26s} {len(d)} draws ({failures} failed) {time.time() - t0:6.1f}s")
    return {"draws": pd.DataFrame(rows), "summary": pd.DataFrame(summ)}
