#!/usr/bin/env python3
"""What does the top-N basket actually HOLD?

The breadth sweep says the composite beats the equal-weight universe by
~19 bp/month at top-14 but beats SPY by ~2 bp/month. That gap means the
"edge" is mostly a market tilt, not selection. This file quantifies the
tilt:

  * beta and R-squared of the basket's monthly return against SPY,
  * the share of basket names that are broad-market funds,
  * the basket's weighted expense ratio against SPY's.

A basket with beta 1.0, R-squared 0.95 and 70% broad-market names is a
levered SPY proxy. That is a perfectly good thing to own -- but it is
not what a "factor model" sounds like, and it should be bought as a
market position rather than marketed as selection.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from breadth_sweep import WEIGHT_SETS, get_frame  # noqa: E402
from selector import normalize_weights, rank_etfs  # noqa: E402

BROAD = {"SPY", "IVV", "VOO", "VTI", "SCHB", "SCHX", "ITOT", "IWV", "SPLR"}
TOP_NS = [1, 3, 5, 8, 11, 14, 17, 22, 28]


def main() -> None:
    frame = get_frame()
    w = {name: normalize_weights(ws) for name, ws in WEIGHT_SETS.items()}
    dates = sorted(frame["date"].unique())

    # Monthly return series per fund (from the forward returns we already
    # have) so we can build a basket return series and regress it on SPY.
    fwd_by_date = {d: frame[frame["date"] == d].set_index("ticker")["fwd_1m"]
                   for d in dates}
    spy_ret = pd.Series({d: fwd_by_date[d].get("SPY", np.nan) for d in dates})

    rows = []
    for name, weights in w.items():
        basket_ret = {n: [] for n in TOP_NS}
        comp_broad = {n: [] for n in TOP_NS}
        comp_fee = {n: [] for n in TOP_NS}
        fee = frame.groupby("ticker")["expense_ratio"].median()
        for d in dates:
            g = frame[frame["date"] == d]
            if len(g) < 5:
                continue
            scored = rank_etfs(g.copy(), weights)
            for n in TOP_NS:
                gg = scored.dropna(subset=["composite_score", "fwd_1m"])
                if len(gg) < n + 2:
                    continue
                tt = gg.nsmallest(n, "rank")
                basket_ret[n].append((d, float(tt["fwd_1m"].mean())))
                comp_broad[n].append(float(tt["ticker"].isin(BROAD).mean()))
                fees = tt["ticker"].map(fee).dropna()
                comp_fee[n].append(float(fees.mean()) if len(fees) else np.nan)
        for n in TOP_NS:
            s = pd.Series(dict(basket_ret[n]))
            joined = pd.concat([s.rename("basket"), spy_ret.rename("spy")],
                               axis=1).dropna()
            if len(joined) < 30:
                continue
            beta = float(joined.cov().iloc[0, 1] / joined["spy"].var())
            r2 = float(joined.corr().iloc[0, 1] ** 2)
            rows.append({
                "weight_set": name, "top_n": n,
                "beta_vs_spy": beta, "r2_vs_spy": r2,
                "pct_broad_names": float(np.mean(comp_broad[n])),
                "basket_expense_pct": float(np.nanmean(comp_fee[n])) * 100,
                "n_dates": len(joined),
            })
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "BREADTH_COMPOSITION.csv"), index=False)
    pd.set_option("display.width", 200)
    for name in WEIGHT_SETS:
        sub = res[res.weight_set == name]
        print(f"\n=== {name} " + "=" * (58 - len(name)))
        print(sub[["top_n", "beta_vs_spy", "r2_vs_spy", "pct_broad_names",
                   "basket_expense_pct"]].round(3).to_string(index=False))
    print("\nWrote BREADTH_COMPOSITION.csv")


if __name__ == "__main__":
    main()
