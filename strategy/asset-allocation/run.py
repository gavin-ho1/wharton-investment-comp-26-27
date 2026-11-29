"""Stage 2: holding weights by Bayes-Stein shrinkage and joint Sharpe maximization with
sector constraints.
"""
from __future__ import annotations

from pathlib import Path
import sys
import argparse
import json
import os

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.allocation import (ROOT, describe_prices, install_offline_yfinance, load_config, load_script,
                    price_dir, resolve_date, sha256)


def main(config_path):
    cfg = load_config(config_path, "asset")
    hc = cfg["holding_weights"]
    directory = price_dir(cfg)
    describe_prices(directory)
    last = resolve_date(hc["last_price_date"])
    install_offline_yfinance(directory, last)

    budgets_file = ROOT / cfg["sector_budgets_file"]
    if not budgets_file.exists():
        raise FileNotFoundError(f"{budgets_file.relative_to(ROOT)} not found: run sector-allocation/run.py first")
    budgets = pd.read_csv(budgets_file, index_col=0)["weight"].round(hc["budget_rounding_decimals"])
    if abs(budgets.sum() - 1.0) > 1e-9:
        raise ValueError(f"rounded sector budgets sum to {budgets.sum():.6f}, not 1; "
                         "choose budgets explicitly before running stage 2")

    m = load_script(ROOT / hc["script"], "bayes_stein")
    script_budgets = pd.Series(m.SECTOR_ALLOCATION)
    if set(script_budgets.index) != set(budgets.index):
        raise ValueError(f"stage-1 sectors differ from the script's sleeves: "
                         f"{sorted(set(script_budgets.index) ^ set(budgets.index))}")
    same = (budgets.reindex(script_budgets.index) - script_budgets).abs().max() < 1e-12
    print(f"stage-1 budgets (rounded to {hc['budget_rounding_decimals']} decimals) "
          f"{'equal' if same else 'DIFFER FROM'} the budgets hardcoded in the original script", flush=True)
    m.SECTOR_ALLOCATION = {s: float(budgets[s]) for s in script_budgets.index}

    out = ROOT / cfg["output_dir"] / "holding_weights"
    out.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(out)                       # the script writes its outputs to the working directory
    try:
        m.main()
    finally:
        os.chdir(cwd)

    table = pd.read_csv(out / "bayes_stein_weights.csv", index_col=0)
    weights = pd.DataFrame({"ticker": table.index, "weight": table["Weight"].values,
                            "sector": table["Sector"].values, "type": table["Type"].values})
    weights.to_csv(out / "weights.csv", index=False)

    submitted = pd.read_csv(ROOT / hc["submitted_outputs_dir"] / "bayes_stein_weights.csv", index_col=0)["Weight"]
    if set(submitted.index) != set(table.index):
        raise ValueError(f"holdings differ from the submitted portfolio: {sorted(set(submitted.index) ^ set(table.index))}")
    comparison = pd.DataFrame({"submitted": submitted, "reproduced": table["Weight"].reindex(submitted.index)})
    comparison["difference"] = comparison.reproduced - comparison.submitted
    comparison.rename_axis("ticker").to_csv(out / "comparison_to_submitted.csv")
    identical = bool((comparison.difference == 0).all())
    (out / "run_info.json").write_text(json.dumps({
        "config": str(config_path), "price_mode": cfg["prices"]["mode"],
        "price_dir": str(directory.relative_to(ROOT)), "last_price_date": last.isoformat(),
        "script_sha256": sha256(ROOT / hc["script"]), "sector_budgets_equal_script": bool(same),
        "identical_to_submitted": identical,
        "max_abs_weight_difference": float(comparison.difference.abs().max()),
        "mean_abs_weight_difference": float(comparison.difference.abs().mean())}, indent=2))

    print(f"\nholdings: {len(table)} | max |reproduced - submitted| = "
          f"{comparison.difference.abs().max() * 100:.3f} pp | mean = {comparison.difference.abs().mean() * 100:.3f} pp")
    print("IDENTICAL to the submitted weights." if identical else
          "Not identical to the submitted weights: joint optimization replaces independent sleeves; "
          "Monte Carlo return estimates also differ slightly from the submitted run "
          "(see projections/research/reproduction_20261107).")
    print(f"outputs: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
