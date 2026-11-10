"""Does each model reproduce the features of history it is supposed to capture?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from portfolio_mc.backtesting.walkforward import portfolio_target
from portfolio_mc.simulation.engine import model_rng


def _acf(x, lags):
    x = x - x.mean()
    d = (x * x).sum()
    return np.array([(x[k:] * x[:-k]).sum() / d for k in range(1, lags + 1)])


def _corr_stats(R, port):
    C = np.corrcoef(R, rowvar=False)
    iu = np.triu_indices(C.shape[0], 1)
    q = np.quantile(port, 0.2)
    lo, hi = port <= q, port > q
    def avg(mask):
        if mask.sum() < 5:
            return np.nan
        Cm = np.corrcoef(R[mask], rowvar=False)
        return float(np.nanmean(Cm[iu]))
    return float(np.nanmean(C[iu])), avg(lo), avg(hi)


def _stats(port, R):
    a1, a2 = _acf(np.abs(port), 12), _acf(port ** 2, 12)
    corr_all, corr_crash, corr_rest = _corr_stats(R, port) if R.shape[1] > 1 else (np.nan,) * 3
    return {"mean_annual": 12 * port.mean(), "vol_annual": np.sqrt(12) * port.std(ddof=1),
            "skewness": float(stats.skew(port)), "excess_kurtosis": float(stats.kurtosis(port)),
            "q01": float(np.quantile(port, 0.01)), "q05": float(np.quantile(port, 0.05)),
            "acf_abs_lag1": a1[0], "acf_abs_mean_1_12": a1.mean(), "acf_sq_lag1": a2[0],
            "avg_corr": corr_all, "avg_corr_crash_months": corr_crash, "avg_corr_other_months": corr_rest,
            "_acf_abs": a1}


def history_vs_simulation(lc, data, port, fitted: dict, n_paths=300, n_months=None) -> dict:
    c = lc.cfg
    dt, w, info = portfolio_target(data, port, c.backtest.portfolio_start_month)
    hist_R = np.log1p(dt.asset_monthly.values)
    cash_g = (1 + c.portfolio.cash_annual_return) ** (1 / 12)
    hp = np.log(np.exp(hist_R) @ w[:-1] + w[-1] * cash_g)
    T = n_months or len(hp)
    rows = {"historical": _stats(hp, hist_R)}
    samples = {"historical": hp}
    acfs = {"historical": rows["historical"].pop("_acf_abs")}
    for name, m in fitted.items():
        idx = [m.assets.index(a) for a in dt.assets]
        sim = m.simulate(n_paths, T, model_rng(c.run.random_seed, f"diag:{name}"), start="stationary").asset_log[:, :, idx]
        sp = np.log(np.exp(sim) @ w[:-1] + w[-1] * cash_g)          # (P, T)
        per = [_stats(sp[i], sim[i]) for i in range(min(n_paths, 200))]
        acfs[name] = np.mean([p.pop("_acf_abs") for p in per], axis=0)
        agg = pd.DataFrame(per).mean().to_dict()
        # pooled distribution moments are more stable than per-path averages for tails
        flat = sp.ravel()
        agg.update({"skewness": float(stats.skew(flat)), "excess_kurtosis": float(stats.kurtosis(flat)),
                    "q01": float(np.quantile(flat, 0.01)), "q05": float(np.quantile(flat, 0.05))})
        rows[name] = agg
        samples[name] = flat
    table = pd.DataFrame(rows).T
    table.index.name = "source"
    return {"table": table, "samples": samples, "acf_abs": acfs, "target_info": info,
            "n_hist_months": len(hp)}
