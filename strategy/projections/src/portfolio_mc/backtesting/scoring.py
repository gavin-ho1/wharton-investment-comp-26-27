"""Forecast evaluation: proper scoring rules, calibration and tail-coverage tests."""
from __future__ import annotations

import numpy as np
from scipy import stats


def crps_ensemble(x: np.ndarray, y: float) -> float:
    xs = np.sort(x)
    n = len(xs)
    i = np.arange(1, n + 1)
    e_xx = 2.0 / n ** 2 * np.sum((2 * i - n - 1) * xs)
    return float(np.mean(np.abs(xs - y)) - 0.5 * e_xx)


LOG_SCORE_FLOOR = 1e-4   # density floor (per unit of log return)


def kde_log_score(x: np.ndarray, y: float) -> float:
    if np.std(x) == 0:
        return float(np.log(LOG_SCORE_FLOOR))
    return float(np.log(max(stats.gaussian_kde(x)(y)[0], LOG_SCORE_FLOOR)))


def kupiec_pof(hits: np.ndarray, p: float) -> float:
    n, x = len(hits), int(np.sum(hits))
    if n == 0:
        return np.nan
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - ph) if x < n else 0.0) + (x * np.log(ph) if x > 0 else 0.0)
    return float(stats.chi2.sf(-2 * (ll0 - ll1), 1))


def christoffersen_independence(hits: np.ndarray) -> float:
    h = np.asarray(hits, int)
    if len(h) < 3 or h.sum() == 0 or h.sum() == len(h):
        return np.nan
    a, b = h[:-1], h[1:]
    n00, n01 = np.sum((a == 0) & (b == 0)), np.sum((a == 0) & (b == 1))
    n10, n11 = np.sum((a == 1) & (b == 0)), np.sum((a == 1) & (b == 1))
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(k, q):
        return k * np.log(q) if k > 0 else 0.0
    l0 = ll(n00 + n10, 1 - p) + ll(n01 + n11, p)
    l1 = ll(n00, 1 - p01) + ll(n01, p01) + ll(n10, 1 - p11) + ll(n11, p11)
    return float(stats.chi2.sf(-2 * (l0 - l1), 1))


def forecast_record(draws: np.ndarray, y: float, var_levels, interval_levels) -> dict:
    rec = {"realized": y, "pred_mean": float(draws.mean()), "pred_var": float(draws.var()),
           "pit": float(np.mean(draws <= y)), "crps": crps_ensemble(draws, y),
           "log_score_kde": kde_log_score(draws, y)}
    for q in var_levels:
        v = float(np.quantile(draws, 1 - q))
        tail = draws[draws <= v]
        rec[f"var{q:g}"] = v
        rec[f"es{q:g}"] = float(tail.mean()) if len(tail) else v
        rec[f"hit{q:g}"] = bool(y < v)
    for lvl in interval_levels:
        lo, hi = np.quantile(draws, [(1 - lvl) / 2, 1 - (1 - lvl) / 2])
        rec[f"cover{lvl:g}"] = bool(lo <= y <= hi)
    return rec


def summarize_records(df, var_levels, interval_levels, h: int) -> dict:
    floor = np.log(LOG_SCORE_FLOOR)
    out = {"n_forecasts": len(df), "mean_crps": float(df["crps"].mean()),
           "mean_log_score_kde": float(df["log_score_kde"].mean()),
           "median_log_score_kde": float(df["log_score_kde"].median()),
           "n_log_score_floored": int((df["log_score_kde"] <= floor + 1e-12).sum())}
    ks = stats.kstest(df["pit"].values, "uniform")
    out["pit_ks_stat"] = float(ks.statistic)
    out["pit_ks_pvalue" + ("" if h == 1 else "_overlapping_invalid")] = float(ks.pvalue)
    out["pit_mean"] = float(df["pit"].mean())
    out["pit_var_ratio_to_uniform"] = float(df["pit"].var() / (1 / 12))
    for q in var_levels:
        hits = df[f"hit{q:g}"].values.astype(bool)
        out[f"var{q:g}_hit_rate"] = float(hits.mean())
        out[f"var{q:g}_expected_rate"] = 1 - q
        if h == 1:
            out[f"var{q:g}_kupiec_p"] = kupiec_pof(hits, 1 - q)
            out[f"var{q:g}_christoffersen_p"] = christoffersen_independence(hits)
        es_pred = df.loc[hits, f"es{q:g}"]
        out[f"es{q:g}_ratio"] = float(df.loc[hits, "realized"].mean() / es_pred.mean()) if hits.any() else np.nan
    for lvl in interval_levels:
        out[f"coverage{lvl:g}"] = float(df[f"cover{lvl:g}"].mean())
    if "realized_var_proxy" in df:
        v = df["pred_var"].clip(lower=1e-12)
        rv = df["realized_var_proxy"]
        out["vol_qlike"] = float(np.mean(np.log(v) + rv / v))
        out["vol_rmse_sd"] = float(np.sqrt(np.mean((np.sqrt(v) - np.sqrt(rv)) ** 2)))
    if "pred_avg_corr" in df and df["pred_avg_corr"].notna().any():
        m = df["pred_avg_corr"].notna() & df["realized_avg_corr"].notna()
        out["corr_rmse"] = float(np.sqrt(np.mean((df.loc[m, "pred_avg_corr"] - df.loc[m, "realized_avg_corr"]) ** 2)))
    return out
