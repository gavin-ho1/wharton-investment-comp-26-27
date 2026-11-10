"""Diagnostics for the README's reproducibility section: why the rerun holding weights
differ from the submitted ones.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from shared.allocation import ROOT, install_offline_yfinance, load_config, load_script, price_dir, resolve_date  # noqa: E402


def price_input_check(cfg):
    """The submitted run saved each holding's in-sample mean return (Hist_Return_ref =
    mean daily return x 252), a direct function of its price inputs. Compare with the rerun."""
    hc = cfg["holding_weights"]
    sub = pd.read_csv(ROOT / hc["submitted_outputs_dir"] / "bayes_stein_returns.csv", index_col=0)
    rer = pd.read_csv(ROOT / cfg["output_dir"] / "holding_weights" / "bayes_stein_returns.csv", index_col=0)
    rer = rer.reindex(sub.index)
    n_obs = 1710                                   # daily observations in the window (both runs)
    out = pd.DataFrame({
        "hist_return_submitted": sub.Hist_Return_ref, "hist_return_rerun": rer.Hist_Return_ref,
        "sum_of_daily_returns_diff": (sub.Hist_Return_ref - rer.Hist_Return_ref) * n_obs / 252,
        "mc_return_submitted": sub.MC_Return, "mc_return_rerun": rer.MC_Return,
        "mc_return_diff": sub.MC_Return - rer.MC_Return})
    out.rename_axis("ticker").to_csv(HERE / "price_input_check.csv")
    d = out.sum_of_daily_returns_diff.abs()
    print(f"price inputs: {int((d < 1e-12).sum())} of {len(d)} holdings identical; "
          f"largest difference in the sum of daily returns {d.max():.1e}")
    print(f"simulated (MC) returns: mean difference {out.mc_return_diff.mean():+.5f}, "
          f"largest {out.mc_return_diff.abs().max():.4f}")


def seed_sweep(cfg):
    hc = cfg["holding_weights"]
    directory, last = price_dir(cfg), resolve_date(hc["last_price_date"])
    sub = pd.read_csv(ROOT / hc["submitted_outputs_dir"] / "bayes_stein_returns.csv", index_col=0)
    rows = []
    for seed, paths in [(42, 2000), (42, 1000), (42, 5000), (42, 10000), (0, 2000), (1, 2000),
                        (7, 2000), (123, 2000), (2026, 2000)]:
        install_offline_yfinance(directory, last)
        m = load_script(ROOT / hc["script"], f"bayes_stein_{seed}_{paths}")
        m.MC_SEED, m.MC_PATHS = seed, paths
        work = ROOT / cfg["output_dir"] / "seed_sweep" / f"seed{seed}_paths{paths}"
        work.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd(); os.chdir(work)
        try:
            m.main()
        finally:
            os.chdir(cwd)
        r = pd.read_csv(work / "bayes_stein_returns.csv", index_col=0).reindex(sub.index)
        rows.append({"seed": seed, "paths": paths,
                     "max_mc_return_diff": float((r.MC_Return - sub.MC_Return).abs().max()),
                     "max_weight_diff": float((r.Weight - sub.Weight).abs().max())})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "seed_sweep.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed-sweep", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, "asset")
    price_input_check(cfg)
    if a.seed_sweep:
        seed_sweep(cfg)
