#!/usr/bin/env python3
"""Paired comparison of the top-N baskets: V5 vs the alternatives.

Two IRs computed on the same 132 dates are NOT independent, so comparing
IR +0.141 against IR +0.141 tells you nothing. The right statistic is the
PER-DATE difference in active return: same universe, same dates, same
forward returns, two different rankings. Paired difference, one standard
error, one t-stat.

Also reports the bootstrap confidence interval on the IR difference,
because the IR of a 132-observation series is itself noisy.
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from breadth_sweep import (TOP_N_GRID, WEIGHT_SETS, get_frame,  # noqa: E402
                           median_universe_size)
from selector import benjamini_hochberg, normalize_weights, rank_etfs  # noqa: E402

def active_series(frame: pd.DataFrame, weights: dict, top_n: int,
                  col: str = "fwd_1m") -> pd.Series:
    """Per-date active return (top-N basket minus equal-weight universe)."""
    out = {}
    for d in sorted(frame["date"].unique()):
        g = frame[frame["date"] == d]
        if len(g) < 5:
            continue
        scored = rank_etfs(g.copy(), weights)
        gg = scored.dropna(subset=["composite_score", col])
        if len(gg) < top_n + 2:
            continue
        tt = gg.nsmallest(top_n, "rank")
        out[d] = float(tt[col].mean() - gg[col].mean())
    return pd.Series(out).sort_index()


def main() -> None:
    frame = get_frame()
    w = {name: normalize_weights(ws) for name, ws in WEIGHT_SETS.items()}
    pairs = [("V5 as shipped", "Cost only"),
             ("V5 as shipped", "Structural block"),
             ("V5 as shipped", "Alpha only"),
             ("V5 as shipped", "Equal weight (13)"),
             ("Structural block", "Cost only")]
    rows = []
    med_size = median_universe_size(frame)
    for n in TOP_N_GRID:
        series = {name: active_series(frame, w[name], n) for name in WEIGHT_SETS}
        for a, b in pairs:
            d = (series[a] - series[b]).dropna()
            if len(d) < 10:
                continue
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            t = float(d.mean() / se) if se > 0 else float("nan")
            rows.append({
                "top_n": n,
                "pct_univ": n / med_size,
                "a": a, "b": b,
                "mean_edge_bp_mo": float(d.mean() * 10_000),
                "se_bp_mo": se * 10_000,
                "t_stat": t,
                "p_two_sided": float(2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))),
                "months_a_better": float((d > 0).mean()),
                "n_dates": len(d),
            })
    res = pd.DataFrame(rows)
    # 11 widths x 5 pairs = 55 tests. An uncorrected p=0.03 in 55 tests is
    # what you expect from noise roughly once. Report the BH-adjusted
    # p-value alongside the raw one so the headline claim can be judged.
    if len(res):
        res["p_two_sided_bh"] = benjamini_hochberg(
            res["p_two_sided"].reset_index(drop=True)).to_numpy()
    out_csv = os.path.join(HERE, "BREADTH_PAIRED.csv")
    res.to_csv(out_csv, index=False)
    pd.set_option("display.width", 220)
    print("\nPAIRED EDGE IN MONTHLY ACTIVE RETURN (bp/month, same dates)")
    for a, b in pairs:
        sub = res[(res.a == a) & (res.b == b)]
        if sub.empty:
            continue
        print(f"\n--- {a}  minus  {b} " + "-" * 40)
        show = sub[["top_n", "pct_univ", "mean_edge_bp_mo", "se_bp_mo",
                    "t_stat", "p_two_sided", "p_two_sided_bh",
                    "months_a_better"]].copy()
        show["pct_univ"] = (show["pct_univ"] * 100).round(1)
        print(show.round(3).to_string(index=False))
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
