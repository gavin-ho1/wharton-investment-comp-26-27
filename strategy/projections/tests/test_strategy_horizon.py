from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml

from portfolio_mc.config import load_config
from portfolio_mc.reporting.figures import FigureWriter, terminal_wealth

ROOT = Path(__file__).resolve().parents[1]


def test_current_forecast_uses_report_goal_and_horizon():
    forecast = yaml.safe_load((ROOT / "configs/current_asset_forecast.yaml").read_text())
    lc = load_config(ROOT / forecast["base_config"])
    s = lc.cfg.simulation
    assert (s.horizon_months, s.target_wealth, s.initial_wealth) == (72, 900000, 300000)
    assert s.n_paths == 10000
    assert lc.cfg.primary_model == "bates"
    assert lc.cfg.accounting.transaction_cost_bps == 10
    geometry = yaml.safe_load((ROOT / "configs/current_geometry_forecast.yaml").read_text())
    assert geometry["horizon_months"] == s.horizon_months
    assert geometry["contributions"] == [{"month": 12, "amount": 150000}]
    assert geometry["geometry"]["window"] == 60
    assert geometry["geometry"]["reference_windows"] == 252
    case = next(c for c in geometry["cases"] if c["name"] == "cut35_bil_gold3pct_50_50")
    assert case["retention"] == 0.35
    assert case["parking"] == [{"asset": "BIL", "weight": 0.5}, {"asset": "GLD_inflation", "weight": 0.5}]


@pytest.mark.parametrize("months", [60, 72])
def test_terminal_plot_uses_actual_horizon(tmp_path, monkeypatch, months):
    fw = FigureWriter(tmp_path, ["bates"], False, 80, "test", months)
    labels = []
    def capture(fig, *args):
        labels.append(fig.axes[0].get_xlabel())
        plt.close(fig)
    monkeypatch.setattr(fw, "save", capture)
    result = SimpleNamespace(terminal=np.array([400000, 500000, 900000]), summary={"p_target_at_horizon": 1 / 3})
    terminal_wealth(fw, {("A", "annual", "bates"): result}, "A", "annual", 900000, 450000)
    assert f"month {months}" in labels[0]
