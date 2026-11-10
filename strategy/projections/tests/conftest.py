from pathlib import Path

import numpy as np
import pytest

from portfolio_mc.config import load_config
from portfolio_mc.data.synthetic import generate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "default.yaml"


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    generate(d, seed=123)
    return d


def small_overrides(d: Path, **extra):
    ov = {
        "data.assets.file": str(d / "synthetic_asset_prices_daily.csv"),
        "data.factors.file": str(d / "synthetic_factor_returns_daily.csv"),
        "portfolio.weights_file": str(d / "synthetic_portfolio_weights.csv"),
        "portfolio.sector_file": str(d / "synthetic_sectors.csv"),
        "portfolio.sector_targets_file": str(d / "synthetic_sector_targets.csv"),
        "simulation.n_paths": 2000, "simulation.batch_size": 1000,
        "simulation.drift_calibration_paths": 4000,
        "run.output_dir": str(d / "out"),
    }
    ov.update(extra)
    return ov


@pytest.fixture(scope="session")
def lc(synth_dir):
    return load_config(DEFAULT, small_overrides(synth_dir))


@pytest.fixture(scope="session")
def market(lc):
    from portfolio_mc.data.market import load_market_data
    from portfolio_mc.integration.portfolio_adapter import load_portfolio
    port = load_portfolio(lc)
    return port, load_market_data(lc, port.assets)


@pytest.fixture(scope="session")
def er(lc, market):
    from portfolio_mc.calibration.expected_returns import build_expected_returns
    port, data = market
    return build_expected_returns(lc, data, port.assets)


@pytest.fixture(scope="session")
def fitted(lc, market):
    from portfolio_mc.models.registry import build_model, enabled_models
    _, data = market
    return {n: build_model(lc, n).fit(data) for n in enabled_models(lc)}


@pytest.fixture
def rng():
    return np.random.default_rng(0)
