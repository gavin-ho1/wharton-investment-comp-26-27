"""Rolling-origin (walk-forward) validation of predictive return distributions."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from portfolio_mc.backtesting.scoring import forecast_record, summarize_records
from portfolio_mc.calibration.expected_returns import jorion_bayes_stein
from portfolio_mc.data.market import DataError, MarketData
from portfolio_mc.models.registry import build_model
from portfolio_mc.simulation.engine import model_rng


def market_target(data: MarketData) -> MarketData:
    mk = data.market_factor
    am = data.factor_monthly[[mk]].rename(columns={mk: "MARKET"})
    ad = None if data.factor_daily is None else data.factor_daily[[mk]].rename(columns={mk: "MARKET"})
    return replace(data, asset_monthly=am, asset_daily=ad, notes=["backtest target: market factor"])


def portfolio_target(data: MarketData, port, start_month):
    if start_month is None:
        start = data.asset_monthly.apply(lambda s: s.first_valid_index()).max()
    else:
        start = pd.Period(start_month, "M")
    am = data.asset_monthly.loc[start:]
    keep = [a for a in am.columns if am[a].notna().all()]
    if not keep:
        raise DataError(f"no held asset has complete monthly history from {start}")
    w = pd.Series(port.weights[:-1], index=port.assets)
    cov = float(w[keep].sum() / w.sum())
    wr = w[keep] / w.sum()            # keep the cash share; renormalize risky weights only
    wr = wr / wr.sum() * (1 - port.cash_weight)
    weights = np.append(wr.values, port.cash_weight)
    d = data.subset_assets(keep)
    d = replace(d, asset_monthly=d.asset_monthly.loc[start:],
                asset_daily=None if d.asset_daily is None else d.asset_daily.loc[d.asset_daily.index.to_period("M") >= start])
    return d, weights, {"start": str(start), "n_assets": len(keep), "n_held": len(port.assets),
                        "risky_weight_coverage": cov}


def _portfolio_log(asset_log, weights, cash_g):
    G = np.exp(asset_log)
    return np.log(G @ weights[:-1] + weights[-1] * cash_g).sum(axis=-1)


def run_backtest(lc, data: MarketData, port, log=print) -> dict:
    c = lc.cfg
    b = c.backtest
    cash_g = (1 + c.portfolio.cash_annual_return) ** (1 / 12)
    H = max(b.horizons_months)
    records, params_rows, target_info = [], [], {}
    for target in b.targets:
        if target == "market_factor":
            dt, w = market_target(data), np.array([1.0, 0.0])
            target_info[target] = {"start": str(dt.asset_monthly.index.min()), "n_assets": 1}
        else:
            dt, w, info = portfolio_target(data, port, b.portfolio_start_month)
            if info["risky_weight_coverage"] < b.min_portfolio_weight_coverage:
                raise DataError(f"backtest portfolio covers only {info['risky_weight_coverage']:.1%} of risky "
                                f"weight (min {b.min_portfolio_weight_coverage:.0%}); move "
                                "backtest.portfolio_start_month later or use the market_factor target")
            target_info[target] = info
        months = dt.asset_monthly.index
        if len(months) < b.min_train_months + H:
            raise DataError(f"backtest target {target}: {len(months)} months < min_train_months + max horizon")
        origins = months[b.min_train_months - 1: len(months) - 1: b.step_months]
        dly = dt.asset_daily
        log(f"[backtest] target={target}: {len(origins)} origins {origins[0]}..{origins[-1]}, "
            f"{dt.asset_monthly.shape[1]} assets")
        for name in b.models:
            t0 = time.time()
            model, er_g, last_fit = None, None, None
            for k, origin in enumerate(origins):
                train_all = dt.upto(origin)
                if model is None or (k - last_fit) >= b.refit_every_months // b.step_months:
                    train = train_all
                    if b.window == "rolling":
                        train = train_all.window(origin - (b.rolling_months - 1))
                    model = build_model(lc, name).fit(train)
                    last_fit = k
                    params_rows.append({"target": target, "model": name, "refit_month": str(origin),
                                        **model.get_parameters()})
                    if b.drift_mode == "common_expected_returns":
                        panel = train.common_asset_window(c.estimation.min_common_months)
                        bs = jorion_bayes_stein(panel.values, c.expected_returns.bayes_stein_covariance)
                        er_g = 1.0 + bs.mu_bs
                else:
                    model.condition(train_all)
                rng = model_rng(c.run.random_seed, f"bt:{target}:{name}", k)
                sim = model.simulate(b.n_draws, H, rng, start="current")
                logr = sim.asset_log
                if b.drift_mode == "common_expected_returns":
                    delta, _ = model.reconciliation_delta(er_g, model_rng(c.run.random_seed, name, 1, k))
                    logr = logr + delta
                for h in b.horizons_months:
                    fut = [origin + j for j in range(1, h + 1)]
                    if fut[-1] > months[-1]:
                        continue
                    real = dt.asset_monthly.loc[fut]
                    if real.isna().any().any():
                        continue
                    y = float(_portfolio_log(np.log1p(real.values), w, cash_g))
                    draws = _portfolio_log(logr[:, :h, :], w, cash_g)
                    rec = forecast_record(draws, y, b.var_levels, b.interval_levels)
                    rec.update({"target": target, "model": name, "horizon": h, "origin": str(origin)})
                    if dly is not None:
                        dd = dly.loc[dly.index.to_period("M").isin(fut)]
                        if dd.notna().all().all() and len(dd) > 2:
                            pr = np.log1p(dd.values @ w[:-1] + w[-1] * (cash_g ** (1 / c.simulation.days_per_month) - 1))
                            rec["realized_var_proxy"] = float((pr ** 2).sum())
                            if h == 1 and dd.shape[1] > 1:
                                C = np.corrcoef(dd.values, rowvar=False)
                                iu = np.triu_indices(C.shape[0], 1)
                                rec["realized_avg_corr"] = float(np.nanmean(C[iu]))
                                P = np.corrcoef(logr[:, 0, :], rowvar=False)
                                rec["pred_avg_corr"] = float(np.nanmean(P[iu]))
                    if "realized_var_proxy" not in rec:
                        rec["realized_var_proxy"] = (y - rec["pred_mean"]) ** 2
                    records.append(rec)
            log(f"[backtest]   {name:26s} {time.time() - t0:6.1f}s")
    rec_df = pd.DataFrame(records)
    rows = []
    for (target, name, h), g in rec_df.groupby(["target", "model", "horizon"], sort=False):
        rows.append({"target": target, "model": name, "horizon_months": h,
                     **summarize_records(g, b.var_levels, b.interval_levels, h)})
    return {"records": rec_df, "summary": pd.DataFrame(rows), "parameters": pd.DataFrame(params_rows),
            "targets": target_info}
