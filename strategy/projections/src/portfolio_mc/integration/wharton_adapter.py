"""Read saved sector budgets and holding weights from the allocation pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def import_wharton(bs_dir: Path, sector_dir: Path | None, out_dir: Path) -> dict:
    bs_dir, out_dir = Path(bs_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ret = pd.read_csv(bs_dir / "bayes_stein_returns.csv", index_col=0)
    for col in ("Weight", "Sector", "BS_Return", "Type"):
        if col not in ret.columns:
            raise ValueError(f"bayes_stein_returns.csv lacks column {col}")
    ret.index.name = "ticker"
    tot = float(ret["Weight"].sum())
    if abs(tot - 1) > 1e-6:
        raise ValueError(f"Bayes-Stein weights sum to {tot}")
    w = ret[["Weight", "Sector", "Type"]].rename(columns={"Weight": "weight", "Sector": "sector", "Type": "type"})
    w.reset_index().to_csv(out_dir / "weights.csv", index=False)
    er = ret[["BS_Return"]].rename(columns={"BS_Return": "annual_expected_return"})
    er.reset_index().to_csv(out_dir / "expected_returns.csv", index=False)
    cov = pd.read_csv(bs_dir / "bayes_stein_covariance.csv", index_col=0)
    cov = cov.loc[ret.index, ret.index]
    cov.to_csv(out_dir / "covariance_annual.csv")
    eig_min = float(np.linalg.eigvalsh(cov.values).min())
    report = {"bayes_stein_dir": str(bs_dir), "n_assets": len(ret), "weight_sum": tot,
              "n_etf": int((ret["Type"] == "ETF").sum()), "n_stock": int((ret["Type"] == "Stock").sum()),
              "expected_return_convention": "compound_simple (E[annual gross]-1; verified in bayes_stein.py)",
              "covariance_min_eigenvalue": eig_min,
              "portfolio_bs_expected_return": float(ret["Weight"] @ ret["BS_Return"]),
              "warnings": []}
    if eig_min <= 0:
        report["warnings"].append("Bayes-Stein covariance is not positive definite")
    sec_file = bs_dir / "bayes_stein_sectors.csv"
    if sec_file.exists():
        s = pd.read_csv(sec_file)
        s[["Sector", "Target"]].rename(columns={"Sector": "sector", "Target": "target"}).to_csv(
            out_dir / "sector_targets_bayes_stein.csv", index=False)
        report["bayes_stein_sector_targets"] = dict(zip(s.Sector, s.Target.round(4)))
    if sector_dir is not None:
        tw = Path(sector_dir) / "outputs" / "tangency_weights.csv"
        if tw.exists():
            ep = pd.read_csv(tw, index_col=0)["weight"]
            ep.rename_axis("sector").rename("target").reset_index().to_csv(
                out_dir / "sector_targets_entropy_pooling.csv", index=False)
            report["entropy_pooling_sector_weights"] = ep.round(4).to_dict()
            bs_t = report.get("bayes_stein_sector_targets", {})
            names_only_ep = sorted(set(ep.index) - set(bs_t))
            names_only_bs = sorted(set(bs_t) - set(ep.index))
            common = sorted(set(ep.index) & set(bs_t))
            diffs = {k: round(float(bs_t[k] - ep[k]), 4) for k in common if abs(bs_t[k] - ep[k]) > 0.005}
            if names_only_ep or names_only_bs or diffs:
                report["warnings"].append(
                    "Bayes-Stein sector budgets (SECTOR_ALLOCATION in bayes_stein.py) do not match "
                    "the current Entropy Pooling tangency sector weights: "
                    f"sleeves only in EP {names_only_ep}; only in Bayes-Stein {names_only_bs}; "
                    f"budget differences (BS - EP) > 0.5pp: {diffs}. Which stage is authoritative is "
                    "a user decision; the Monte Carlo evaluates the Bayes-Stein weights as given.")
        sp = Path(sector_dir) / "outputs" / "scenario_probabilities.csv"
        if sp.exists():
            q = pd.read_csv(sp)["posterior_prob"].values
            report["entropy_pooling_effective_scenarios"] = float(1.0 / np.sum(q ** 2))
            report["entropy_pooling_note"] = ("posterior probabilities found but the scenario return matrix "
                                              "is not saved, so EP posterior returns cannot be used here; "
                                              "they also should not be: the views already shaped the sector "
                                              "weights, and re-using them as return forecasts would apply them twice.")
    (out_dir / "import_report.json").write_text(json.dumps(report, indent=2))
    return report
