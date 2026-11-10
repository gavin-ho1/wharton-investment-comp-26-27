"""Terminal-wealth summary statistics and Monte Carlo sampling error."""
from __future__ import annotations

import numpy as np
from scipy import stats


def wilson_interval(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(centre - half), float(centre + half)


def quantile_ci(x: np.ndarray, q: float, conf: float = 0.95) -> tuple[float, float]:
    """Distribution-free CI for a quantile from order statistics (binomial)."""
    n = len(x)
    xs = np.sort(x)
    lo = int(stats.binom.ppf((1 - conf) / 2, n, q))
    hi = int(stats.binom.ppf(1 - (1 - conf) / 2, n, q))
    return float(xs[max(lo - 1, 0)]), float(xs[min(hi, n - 1)])


def summarize(terminal, max_dd, crossed, twr_ann, *, target, contributed, percentiles,
              dd_thresholds, es_alpha) -> dict:
    n = len(terminal)
    p = float(np.mean(terminal >= target))
    se = float(np.sqrt(p * (1 - p) / n))
    lo, hi = wilson_interval(p, n)
    out = {
        "n_paths": n,
        "p_target_at_horizon": p,
        "mc_se": se,
        "mc_ci95_low": lo, "mc_ci95_high": hi,
        "p_target_ever_crossed_monthly": float(np.mean(crossed)),
        "median_terminal": float(np.median(terminal)),
        "median_ci95_low": quantile_ci(terminal, 0.5)[0], "median_ci95_high": quantile_ci(terminal, 0.5)[1],
        "mean_terminal": float(np.mean(terminal)),
        "mean_terminal_mc_se": float(np.std(terminal, ddof=1) / np.sqrt(n)),
        "p_below_contributed": float(np.mean(terminal < contributed)),
    }
    for q in percentiles:
        out[f"p{q:g}_terminal"] = float(np.percentile(terminal, q))
    k = max(1, int(np.floor(es_alpha * n)))
    worst = np.sort(terminal)[:k]
    out[f"es{int(round(es_alpha * 100))}_terminal"] = float(worst.mean())
    out[f"var{int(round(es_alpha * 100))}_terminal"] = float(np.sort(terminal)[k - 1])
    tw = np.sort(twr_ann)
    out[f"es{int(round(es_alpha * 100))}_annualized_return"] = float(tw[:k].mean())
    for q in (5, 25, 50, 75, 95):
        out[f"p{q}_annualized_return"] = float(np.percentile(twr_ann, q))
    out["mean_annualized_return"] = float(twr_ann.mean())
    for q in (50, 90, 95):
        out[f"p{q}_max_drawdown"] = float(np.percentile(max_dd, q))
    for th in dd_thresholds:
        out[f"p_drawdown_ge_{int(round(th * 100))}pct"] = float(np.mean(max_dd >= th))
    return out
