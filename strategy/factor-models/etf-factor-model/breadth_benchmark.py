#!/usr/bin/env python3
"""Top-N basket performance against a REAL benchmark (SPY), not just the
equal-weight universe.

The breadth sweep measures active return vs the equal-weight UNIVERSE.
That is the right denominator for "did the ranking pick better funds than
a random pick from the shelf", but it is the wrong one for a buy-and-hold
user, because the universe average is itself a portfolio of 55 funds and
the basket's weights are nowhere near it.

Here the basket is measured against:
  * SPY (the default benchmark everyone actually compares to), and
  * the "broad market" cluster (SPY/IVV/VOO/VTI/SCHB/SCHX/ITOT/IWV/SPLR),
    because a low-cost, low-volatility ranking will naturally load up on
    exactly those funds -- and against SPY alone that looks like leverage
    on the mega-cap, not skill.

The point of this file is the SECOND benchmark: if the top-5% basket only
beats SPY, and does not beat the broad-market cluster, then the model is
making a sector/size bet rather than a selection bet.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from breadth_sweep import TOP_N_GRID, WEIGHT_SETS, get_frame  # noqa: E402
from selector import normalize_weights, rank_etfs  # noqa: E402

BROAD = {"SPY", "IVV", "VOO", "VTI", "SCHB", "SCHX", "ITOT", "IWV", "SPLR"}


def main() -> None:
    frame = get_frame()
    w = {name: normalize_weights(ws) for name, ws in WEIGHT_SETS.items()}
    rows = []
    for d in sorted(frame["date"].unique()):
        g = frame[frame["date"] == d]
        if len(g) < 5:
            continue
        fwd = g.set_index("ticker")["fwd_1m"]
        spy = fwd.get("SPY", np.nan)
        broad = fwd[fwd.index.isin(BROAD)].mean()
        uni = fwd.mean()
        for name, weights in w.items():
            scored = rank_etfs(g.copy(), weights)
            for n in TOP_N_GRID:
                gg = scored.dropna(subset=["composite_score", "fwd_1m"])
                if len(gg) < n + 2:
                    continue
                tt = gg.nsmallest(n, "rank")
                basket = float(tt["fwd_1m"].mean())
                rows.append({"date": d, "weight_set": name, "top_n": n,
                             "basket": basket, "universe": float(uni),
                             "spy": float(spy), "broad": float(broad)})
    df = pd.DataFrame(rows)

    out = []
    for (name, n), grp in df.groupby(["weight_set", "top_n"]):
        a_spy = grp["basket"] - grp["spy"]
        a_broad = grp["basket"] - grp["broad"]
        a_uni = grp["basket"] - grp["universe"]
        out.append({
            "weight_set": name, "top_n": n,
            "vs_universe_bp": a_uni.mean() * 10_000,
            "vs_universe_ir": a_uni.mean() / a_uni.std(ddof=1),
            "vs_spy_bp": a_spy.mean() * 10_000,
            "vs_spy_ir": a_spy.mean() / a_spy.std(ddof=1),
            "vs_broad_bp": a_broad.mean() * 10_000,
            "vs_broad_ir": a_broad.mean() / a_broad.std(ddof=1),
            "hit_vs_broad": float((a_broad > 0).mean()),
            "n_dates": len(a_uni),
        })
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(HERE, "BREADTH_BENCHMARK.csv"), index=False)
    pd.set_option("display.width", 240)
    for name in WEIGHT_SETS:
        sub = res[res.weight_set == name]
        print(f"\n=== {name} " + "=" * (58 - len(name)))
        show = sub[["top_n", "vs_universe_bp", "vs_universe_ir", "vs_spy_bp",
                    "vs_spy_ir", "vs_broad_bp", "vs_broad_ir", "hit_vs_broad"]].round(3)
        print(show.to_string(index=False))
    print("\nWrote BREADTH_BENCHMARK.csv")


if __name__ == "__main__":
    main()
