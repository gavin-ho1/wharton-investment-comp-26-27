"""Reconcile model drifts, simulate returns and apply portfolio accounting."""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from portfolio_mc.simulation.accounting import AccountingSpec, max_drawdown, run_accounting
from portfolio_mc.simulation.metrics import summarize


def model_rng(seed: int, name: str, *tags: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(name.encode()), *tags]))


@dataclass
class ModeDrift:
    mode: str
    delta: np.ndarray                 # added to every monthly log return, per asset
    own_mean_gross: np.ndarray        # stationary E[exp(r)] under the model's own drift
    own_mean_gross_se: np.ndarray
    target_gross: np.ndarray | None
    moments: dict

    @property
    def implied_mean_gross(self) -> np.ndarray:
        """Stationary E[exp(r + delta)] after the shift (equals the target exactly under
        'arithmetic' reconciliation; differs by the model's non-normality otherwise)."""
        return self.own_mean_gross * np.exp(self.delta)


def drift_adjustments(model, er, modes, seed, extra_shift_annual: float = 0.0) -> dict[str, ModeDrift]:
    rng = model_rng(seed, model.name, 1)
    mo = model.stationary_moments(rng)
    own, se = mo["mean_gross"], mo["se_mean_gross"]
    out = {}
    for m in modes:
        if m == "model_own_drift":
            out[m] = ModeDrift(m, np.zeros_like(own), own, se, None, mo)
        else:
            if er is None:
                raise ValueError("Mode A needs expected returns")
            tgt = er.monthly_gross
            if extra_shift_annual:
                from portfolio_mc.calibration.expected_returns import (annual_to_monthly_gross,
                                                                       monthly_gross_to_annual)
                tgt = annual_to_monthly_gross(monthly_gross_to_annual(tgt, er.convention) + extra_shift_annual,
                                              er.convention)
            delta, _ = model.reconciliation_delta(tgt, rng)
            out[m] = ModeDrift(m, delta, own, se, tgt, mo)
    return out


@dataclass
class PolicyResult:
    model: str
    mode: str
    policy: str
    summary: dict
    terminal: np.ndarray
    max_dd: np.ndarray
    twr_ann: np.ndarray
    fan: np.ndarray                      # (len(fan_q), T + 1) wealth percentiles through time
    fan_q: list
    examples: np.ndarray                 # (n_ex, T + 1)
    extra: dict = field(default_factory=dict)


def simulate_portfolio(model, lc, weights_full: np.ndarray, er, *, n_paths=None, modes=None,
                       policies=None, start=None, seed=None, extra_shift_annual: float = 0.0,
                       keep_examples=True) -> dict[tuple[str, str], PolicyResult]:
    c = lc.cfg
    s = c.simulation
    n_paths = n_paths or s.n_paths
    modes = modes or list(s.comparison_modes)
    policies = policies or list(c.accounting.rebalancing_policies)
    start = start or s.start_state
    seed = c.run.random_seed if seed is None else seed
    T = s.horizon_months
    bs = min(s.batch_size, n_paths)
    spec = AccountingSpec.from_config(c, weights_full)
    contributed = s.initial_wealth + spec.contributions.sum()
    drifts = drift_adjustments(model, er, modes, seed, extra_shift_annual)
    fan_q = [5, 10, 25, 50, 75, 90, 95]
    keys = [(m, p) for m in modes for p in policies]
    store = {k: {"term": [], "mdd": [], "cross": [], "twr": [], "wealth": [], "mg": [], "cost": [], "turn": []}
             for k in keys}
    asset_mean = {m: np.zeros(len(model.assets)) for m in modes}
    done, b = 0, 0
    while done < n_paths:
        n = min(bs, n_paths - done)
        sim = model.simulate(n, T, model_rng(seed, model.name, 2, b), start=start)
        for m in modes:
            G = np.exp(sim.asset_log + drifts[m].delta)
            asset_mean[m] += G.mean(axis=(0, 1)) * n
            for p in policies:
                acc = run_accounting(G, spec, p)
                st = store[(m, p)]
                st["term"].append(acc.wealth[:, -1])
                st["mdd"].append(max_drawdown(acc.twr))
                st["cross"].append((acc.wealth[:, 1:] >= s.target_wealth).any(axis=1))
                st["twr"].append(np.prod(1 + acc.twr, axis=1) ** (12.0 / T) - 1.0)
                st["mg"].append(acc.twr.mean(axis=1))
                st["cost"].append(acc.costs)
                st["turn"].append(acc.turnover)
                st["wealth"].append(acc.wealth.astype(np.float64))
        done += n
        b += 1
    out = {}
    for (m, p), st in store.items():
        term = np.concatenate(st["term"])
        mdd = np.concatenate(st["mdd"])
        twr = np.concatenate(st["twr"])
        W = np.concatenate(st["wealth"])
        summ = summarize(term, mdd, np.concatenate(st["cross"]), twr, target=s.target_wealth,
                         contributed=contributed, percentiles=list(s.percentiles),
                         dd_thresholds=list(s.drawdown_thresholds), es_alpha=s.expected_shortfall_alpha)
        mg = np.concatenate(st["mg"])
        from portfolio_mc.validation.moment_contracts import mean_contract
        contract = mean_contract(model)
        summ["mean_contract_status"] = contract["status"]
        summ["drift_reconciliation_method"] = model.common.drift_reconciliation if hasattr(model,"common") else "not_classified"
        summ["finite_mean_headline_eligible"] = bool(contract["finite_monthly_mean"] and summ["drift_reconciliation_method"] == "arithmetic")
        summ["horizon_mean_monthly_return"] = float(mg.mean())
        summ["horizon_expected_annual_return"] = float((1 + mg.mean()) ** 12 - 1)
        summ["mean_transaction_costs"] = float(np.concatenate(st["cost"]).mean())
        summ["mean_turnover"] = float(np.concatenate(st["turn"]).mean())
        d = drifts[m]
        w = weights_full[:-1]
        cash_g = spec.cash_monthly_gross
        stat_port = float(w @ d.implied_mean_gross + weights_full[-1] * cash_g)
        with np.errstate(over="ignore"):   # unstable heavy-tailed moments -> inf, reported as such
            summ["stationary_expected_annual_return_portfolio"] = float(np.power(stat_port, 12.0)) - 1
        lognorm_port = float(w @ np.exp(d.moments["mean_log"] + d.delta + 0.5 * d.moments["var_log"])
                             + weights_full[-1] * cash_g)
        summ["stationary_lognormal_equiv_annual_return_portfolio"] = float(np.power(lognorm_port, 12.0)) - 1
        summ["stationary_mean_log_annual_portfolio"] = float(12 * (w @ (d.moments["mean_log"] + d.delta)))
        summ["drift_calibration_max_rel_se"] = float(np.max(d.own_mean_gross_se / d.own_mean_gross))
        ex = W[: s.n_example_paths] if keep_examples else W[:0]
        out[(m, p)] = PolicyResult(model.name, m, p, summ, term, mdd, twr,
                                   np.percentile(W, fan_q, axis=0), fan_q, ex,
                                   {"asset_mean_gross_horizon": asset_mean[m] / n_paths,
                                    "drift": d})
    return out
