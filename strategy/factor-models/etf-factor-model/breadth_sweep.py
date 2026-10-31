#!/usr/bin/env python3
"""Selection-breadth sweep: how does the top-N bet behave as N grows?

WHY THIS EXISTS
---------------
The validation harness reports a top-3 basket, because 3 is what a
concentrated "pick my three best funds" use case looks like. Alex's actual
use case is different: take the TOP 5% of the universe and buy all of
them. In the 56-fund validation universe, 5% is 3 funds -- but in a real
screening universe of several hundred ETFs, 5% is 15-25 funds, which is a
very different bet: far less idiosyncratic risk, and far less exposure to
the winner's curse (a fund that ranks first because it won a noise draw).

So the top-3 number is the wrong statistic for that use case. This module
sweeps the selection breadth and answers:

  * at what basket size does the composite's ranking advantage (IC +0.182)
    actually turn into basket performance?
  * does the composite beat "cost alone" (IR +0.167 at top-3) once the
    basket is broad enough to dilute single-name noise?

It reuses the shipped `rank_etfs` path, so what is measured is what
ships. The walk-forward frame is cached to `.cache/validation_frame.pkl`
so the sweep itself is instant after the first (network-bound) run.

NOTE ON "TOP 5%": in THIS validation universe the median cross-section is
~53 funds, so the top 5% is ~3 funds — the same as the top-3 basket the
harness already reports. A 5% breadth in a several-hundred-fund live
universe maps to a much larger absolute basket than anything measured
here; the honest reading of this sweep is the SHAPE of the curve (IR is
flat in breadth, mean active return decays mechanically), not a specific
column.

Usage:
    python3 breadth_sweep.py            # sweep (runs the replay if needed)
    python3 breadth_sweep.py --refresh  # force a fresh walk-forward
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import DEFAULT_WEIGHTS, VALIDATION_UNIVERSE  # noqa: E402
from data_loader import fetch_fama_french_factors  # noqa: E402
from selector import normalize_weights, rank_etfs  # noqa: E402
import validation as V  # noqa: E402

CACHE = os.path.join(HERE, ".cache", "validation_frame.pkl")

# Breadth grid. The 56-fund validation universe means:
#   1  fund  =  1.8%   3 funds =  5.4%   8 funds = 14%
#   14 funds = 25%    22 funds = 39%     28 funds = 50%
# Alex's real universe is larger, so "top 5%" there maps onto the
# 14-22 fund columns here.
TOP_N_GRID = [1, 2, 3, 5, 8, 11, 14, 17, 22, 28, 40]

# The 57-ticker VALIDATION_UNIVERSE yields 56 funds with usable history and a
# MEDIAN cross-section of ~53 per rebalance date (it ranges from 43 to 56 as
# funds launch and close). Anything that expresses "how much of the universe is
# this?" must use the measured median, not a hardcoded constant.
# 5% of 53 is ~3 funds; 14 funds is ~26%. See `median_universe_size`.

WEIGHT_SETS: Dict[str, Dict[str, float]] = {
    "V5 as shipped": dict(DEFAULT_WEIGHTS),
    "Cost only": {
        "cost": 1.0, "alpha": 0.0, "return": 0.0, "sharpe": 0.0,
        "sortino": 0.0, "expected_return": 0.0, "momentum": 0.0,
        "low_volatility": 0.0, "value": 0.0, "quality": 0.0, "yield": 0.0,
        "tracking_quality": 0.0, "index_quality": 0.0,
    },
    "Alpha only": {
        "alpha": 1.0, "cost": 0.0, "return": 0.0, "sharpe": 0.0,
        "sortino": 0.0, "expected_return": 0.0, "momentum": 0.0,
        "low_volatility": 0.0, "value": 0.0, "quality": 0.0, "yield": 0.0,
        "tracking_quality": 0.0, "index_quality": 0.0,
    },
    "Structural block": {
        "alpha": 0.25, "tracking_quality": 0.20, "low_volatility": 0.20,
        "index_quality": 0.20, "cost": 0.15, "return": 0.0, "sharpe": 0.0,
        "sortino": 0.0, "expected_return": 0.0, "momentum": 0.0,
        "value": 0.0, "quality": 0.0, "yield": 0.0,
    },
    "Trailing only": {
        "return": 0.34, "sharpe": 0.33, "sortino": 0.33, "alpha": 0.0,
        "cost": 0.0, "expected_return": 0.0, "momentum": 0.0,
        "low_volatility": 0.0, "value": 0.0, "quality": 0.0, "yield": 0.0,
        "tracking_quality": 0.0, "index_quality": 0.0,
    },
    "Equal weight (13)": {d: 1 / 13 for d in DEFAULT_WEIGHTS},
}


# ---------------------------------------------------------------------------
# Frame acquisition
# ---------------------------------------------------------------------------

def get_frame(refresh: bool = False) -> pd.DataFrame:
    """The walk-forward frame (one row per rebalance date x fund).

    Cached, because the replay is network-bound and the sweep is not.
    """
    if os.path.exists(CACHE) and not refresh:
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    print("Running walk-forward replay (network-bound, ~3-6 min)...", flush=True)
    t0 = time.time()
    factors = fetch_fama_french_factors()
    out = V.walk_forward(list(VALIDATION_UNIVERSE), factors,
                         normalize_weights(DEFAULT_WEIGHTS))
    frame = out.frame
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(frame, fh)
    print(f"Replay done in {time.time() - t0:.0f}s -> {len(frame):,} rows, "
          f"{frame['date'].nunique()} rebalance dates", flush=True)
    return frame


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def median_universe_size(frame: pd.DataFrame) -> float:
    """Median number of funds in the cross-section on each rebalance date.

    This is the denominator for "% of universe". It is MEASURED, not
    assumed: the configured universe is 57 tickers, 56 have usable
    history, and the per-date cross-section ranges from 43 to 56 as funds
    launch and are screened out of the regression window.
    """
    sizes = [len(frame[frame["date"] == d]) for d in sorted(frame["date"].unique())]
    sizes = [s for s in sizes if s >= 5]
    return float(np.median(sizes)) if sizes else float("nan")


def sweep(frame: pd.DataFrame) -> pd.DataFrame:
    """Active return of the top-N basket vs the equal-weight universe."""
    dates = sorted(frame["date"].unique())
    # active[weight_set][top_n] = list of per-date active returns
    acc: Dict[str, Dict[int, List[float]]] = {
        name: {n: [] for n in TOP_N_GRID} for name in WEIGHT_SETS}
    acc_h: Dict[str, Dict[int, List[float]]] = {
        name: {n: [] for n in TOP_N_GRID} for name in WEIGHT_SETS}
    universe_sizes: List[int] = []

    weights_norm = {name: normalize_weights(w) for name, w in WEIGHT_SETS.items()}
    med_size = median_universe_size(frame)

    for d in dates:
        g = frame[frame["date"] == d].copy()
        if len(g) < 5:
            continue
        universe_sizes.append(len(g))
        for name, w in weights_norm.items():
            scored = rank_etfs(g, w)
            for n in TOP_N_GRID:
                for col, bucket in (("fwd_1m", acc), ("fwd_h", acc_h)):
                    gg = scored.dropna(subset=["composite_score", col])
                    if len(gg) < n + 2:
                        continue
                    tt = gg.nsmallest(n, "rank")
                    bucket[name][n].append(float(tt[col].mean() - gg[col].mean()))

    rows = []
    for name in WEIGHT_SETS:
        for n in TOP_N_GRID:
            a1 = pd.Series(acc[name][n], dtype=float)
            ah = pd.Series(acc_h[name][n], dtype=float)
            sd1 = a1.std(ddof=1) if len(a1) > 1 else np.nan
            sdh = ah.std(ddof=1) if len(ah) > 1 else np.nan
            rows.append({
                "weight_set": name,
                "top_n": n,
                "pct_of_universe": n / med_size,
                "active_1m_mean_pct": float(a1.mean() * 100) if len(a1) else np.nan,
                "ir_1m": float(a1.mean() / sd1) if sd1 and sd1 > 0 else np.nan,
                "hit_1m": float((a1 > 0).mean()) if len(a1) else np.nan,
                "active_h_mean_pct": float(ah.mean() * 100) if len(ah) else np.nan,
                "ir_h": float(ah.mean() / sdh) if sdh and sdh > 0 else np.nan,
                "hit_h": float((ah > 0).mean()) if len(ah) else np.nan,
                "n_dates": len(a1),
            })
    return pd.DataFrame(rows)


def main() -> None:
    refresh = "--refresh" in sys.argv
    frame = get_frame(refresh=refresh)
    res = sweep(frame)
    out_csv = os.path.join(HERE, "BREADTH_SWEEP.csv")
    res.to_csv(out_csv, index=False)

    pd.set_option("display.width", 200)
    print()
    print("=" * 78)
    print("SELECTION-BREADTH SWEEP -- active return of the top-N basket")
    print("vs the equal-weight universe, 132 monthly rebalance dates")
    print("=" * 78)

    piv = res.pivot(index="weight_set", columns="top_n", values="ir_1m")
    piv = piv.reindex(list(WEIGHT_SETS))
    print("\nINFORMATION RATIO, 1-month non-overlapping forward returns")
    print("(higher is better; ~0.09 is the 1-sigma noise level for 132 obs)")
    print(piv.round(3).to_string())

    piv2 = res.pivot(index="weight_set", columns="top_n", values="active_1m_mean_pct")
    piv2 = piv2.reindex(list(WEIGHT_SETS))
    print("\nMEAN ACTIVE RETURN PER MONTH (%), 1-month non-overlapping")
    print(piv2.round(3).to_string())

    piv3 = res.pivot(index="weight_set", columns="top_n", values="hit_1m")
    piv3 = piv3.reindex(list(WEIGHT_SETS))
    print("\nHIT RATE (share of months the basket beat the universe)")
    print(piv3.round(2).to_string())

    piv4 = res.pivot(index="weight_set", columns="top_n", values="ir_h")
    piv4 = piv4.reindex(list(WEIGHT_SETS))
    print("\nINFORMATION RATIO, 12-month forward returns (overlapping)")
    print(piv4.round(3).to_string())

    print("\n" + "=" * 78)
    print("HEAD TO HEAD: V5 vs cost-only, by breadth")
    print("=" * 78)
    v5 = res[res.weight_set == "V5 as shipped"].set_index("top_n")
    co = res[res.weight_set == "Cost only"].set_index("top_n")
    cmp_rows = []
    for n in TOP_N_GRID:
        cmp_rows.append({
            "top_n": n,
            "pct_univ": v5.loc[n, "pct_of_universe"],
            "V5_ir": v5.loc[n, "ir_1m"],
            "cost_ir": co.loc[n, "ir_1m"],
            "ir_edge": v5.loc[n, "ir_1m"] - co.loc[n, "ir_1m"],
            "V5_mean": v5.loc[n, "active_1m_mean_pct"],
            "cost_mean": co.loc[n, "active_1m_mean_pct"],
            "V5_hit": v5.loc[n, "hit_1m"],
            "cost_hit": co.loc[n, "hit_1m"],
        })
    print(pd.DataFrame(cmp_rows).round(3).to_string(index=False))
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
