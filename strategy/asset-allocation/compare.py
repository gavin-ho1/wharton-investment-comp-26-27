"""Compare independent sleeves and joint optimization on identical saved inputs."""
import sys
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.allocation import ROOT, _check, load_script, sha256
from joint_optimizer import optimize_with_sector_budgets


SCHEMA = {"original_script": str, "returns_file": str, "covariance_file": str,
          "budgets_file": str, "output_dir": str, "objective": str,
          "risk_free_rate": float, "risk_aversion": float,
          "max_weight": float, "min_weight": float}


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    _check(cfg, SCHEMA, "")
    print(f"comparison config: {config_path}\nfully resolved config:\n"
          + yaml.safe_dump(cfg, sort_keys=False), flush=True)
    original = load_script(ROOT / cfg["original_script"], "original_bayes_stein")
    table = pd.read_csv(ROOT / cfg["returns_file"], index_col=0)
    cov = pd.read_csv(ROOT / cfg["covariance_file"], index_col=0)
    budgets = pd.read_csv(ROOT / cfg["budgets_file"], index_col=0)["target"]
    mu, sectors = table["BS_Return"], table["Sector"]
    cov = cov.loc[mu.index, mu.index]
    args = (mu, cov, sectors, budgets, cfg["max_weight"], cfg["min_weight"],
            cfg["objective"], cfg["risk_aversion"], cfg["risk_free_rate"])
    independent, _ = original.optimize_by_sector(*args)
    joint, _ = optimize_with_sector_budgets(*args)
    reproduction_gap = float((independent - table["Weight"]).abs().max())
    if reproduction_gap > 1e-7:
        raise RuntimeError(f"Independent optimizer does not reproduce submitted weights: {reproduction_gap}")

    def metrics(w):
        vol = float(np.sqrt(w @ cov @ w))
        ret = float(w @ mu)
        return {"estimated_annual_return": ret, "estimated_annual_volatility": vol,
                "estimated_sharpe": (ret - cfg["risk_free_rate"]) / vol,
                "effective_holdings": float(1 / (w @ w)),
                "max_weight": float(w.max()), "weight_sum": float(w.sum()),
                "max_sector_budget_error": float((w.groupby(sectors).sum() - budgets).abs().max())}

    comparison = table[["Type", "Sector", "Weight"]].rename(columns={"Weight": "submitted_weight"})
    comparison["independent_reproduced_weight"] = independent
    comparison["joint_weight"] = joint
    comparison["change_pp"] = 100 * (joint - table["Weight"])
    comparison["abs_change_pp"] = comparison.change_pp.abs()
    comparison = comparison.sort_values("abs_change_pp", ascending=False)
    summary = {"interpretation": "Same saved BS returns, covariance, budgets and bounds; no new MC fit. Estimated input-based metrics, not realized returns or forward validation.",
               "independent_reproduction_max_error": reproduction_gap,
               "submitted": metrics(table.Weight), "joint": metrics(joint),
               "one_way_reallocation": float((joint - table.Weight).abs().sum() / 2),
               "max_abs_change_pp": float(comparison.abs_change_pp.max()),
               "mean_abs_change_pp": float(comparison.abs_change_pp.mean()),
               "holdings_changed_over_0_1pp": int((comparison.abs_change_pp > 0.1).sum()),
               "input_sha256": {key: sha256(ROOT / cfg[key]) for key in
                                ("original_script", "returns_file", "covariance_file", "budgets_file")},
               "joint_optimizer_sha256": sha256(Path(__file__).with_name("joint_optimizer.py"))}
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out / "weight_comparison.csv", index_label="ticker")
    pd.DataFrame({"ticker": joint.index, "weight": joint.values,
                  "sector": sectors.reindex(joint.index).values,
                  "type": table.Type.reindex(joint.index).values}).to_csv(out / "weights.csv", index=False)
    pd.DataFrame({"budget": budgets, "submitted": table.Weight.groupby(sectors).sum(),
                  "joint": joint.groupby(sectors).sum()}).to_csv(out / "sector_check.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(json.dumps(summary, indent=2))
    print(comparison.head(15).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    main(parser.parse_args().config)
