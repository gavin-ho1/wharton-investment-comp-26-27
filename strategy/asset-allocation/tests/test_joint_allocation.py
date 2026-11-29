"""Regression checks: cross-sector covariance must affect holding choices."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_optimizer import optimize_with_sector_budgets


def solve(cov, objective="max_sharpe", budgets=None, cap=0.5):
    names = ["a1", "a2", "b1", "b2"]
    return optimize_with_sector_budgets(
        pd.Series(0.10, index=names), pd.DataFrame(cov, index=names, columns=names),
        pd.Series(["A", "A", "B", "B"], index=names),
        {"A": 0.5, "B": 0.5} if budgets is None else budgets,
        cap, 0.01, objective, 2.5, 0.02)[0]


@pytest.mark.parametrize("objective", ["max_sharpe", "min_variance", "utility"])
def test_cross_sector_overlap_changes_weights(objective):
    cov = np.eye(4) * 0.04
    independent = solve(cov, objective)
    cov[0, 2] = cov[2, 0] = 0.03
    joint = solve(cov, objective)
    assert np.allclose(independent, 0.25)
    assert joint.a1 < 0.25 and joint.b1 < 0.25
    assert joint @ cov @ joint < independent @ cov @ independent - 1e-5
    assert joint.a1 + joint.a2 == pytest.approx(0.5, abs=1e-9)
    assert joint.b1 + joint.b2 == pytest.approx(0.5, abs=1e-9)


def test_infeasible_budget_fails():
    with pytest.raises(ValueError, match="capacity"):
        solve(np.eye(4), budgets={"A": 0.8, "B": 0.2}, cap=0.3)


def test_missing_budget_fails():
    with pytest.raises(ValueError, match="match exactly"):
        solve(np.eye(4), budgets={"A": 1.0})


def test_zero_budget_and_relaxed_floor():
    w = solve(np.eye(4), budgets={"A": 1.0, "B": 0.0})
    assert np.allclose(w, [0.5, 0.5, 0, 0])


def test_solver_failure_raises(monkeypatch):
    from types import SimpleNamespace
    import joint_optimizer
    monkeypatch.setattr(joint_optimizer, "minimize", lambda *a, **kw:
                        SimpleNamespace(success=False, message="test failure"))
    with pytest.raises(RuntimeError, match="test failure"):
        solve(np.eye(4))


def test_active_script_uses_joint_solution_on_saved_inputs():
    from shared.allocation import ROOT, load_script
    script = load_script(ROOT / "strategy/asset-allocation/bayes_stein.py", "active_bayes_stein_test")
    saved = ROOT / "strategy/projections/research/settled_original_20261106/source_outputs"
    table = pd.read_csv(saved / "bayes_stein_returns.csv", index_col=0)
    cov = pd.read_csv(saved / "bayes_stein_covariance.csv", index_col=0).loc[table.index, table.index]
    budgets = pd.read_csv(ROOT / "strategy/projections/research/settled_original_20261106/sector_targets_bayes_stein.csv",
                          index_col=0)["target"]
    args = (table.BS_Return, cov, table.Sector, budgets, 0.05, 0.007, "max_sharpe", 2.5, 0.0415)
    active, _ = script.optimize_by_sector(*args)
    expected, _ = optimize_with_sector_budgets(*args)
    assert np.allclose(active, expected, atol=1e-10)
    assert (active.groupby(table.Sector).sum() - budgets).abs().max() < 1e-9
    assert active.min() >= 0 and active.max() <= 0.05 + 1e-9
    old_sharpe = (table.Weight @ table.BS_Return - 0.0415) / np.sqrt(table.Weight @ cov @ table.Weight)
    new_sharpe = (active @ table.BS_Return - 0.0415) / np.sqrt(active @ cov @ active)
    assert new_sharpe > old_sharpe


@pytest.mark.parametrize("mutation, message", [("missing", "missing keys"), ("unknown", "unknown keys")])
def test_comparison_config_fails_loudly(tmp_path, mutation, message):
    import yaml
    from shared.allocation import ROOT
    from compare import main
    cfg = yaml.safe_load((ROOT / "strategy/asset-allocation/configs/comparison.yaml").read_text())
    if mutation == "missing":
        del cfg["risk_free_rate"]
    else:
        cfg["risk_free_rte"] = 0.02
    path = tmp_path / "comparison.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=message):
        main(path)
