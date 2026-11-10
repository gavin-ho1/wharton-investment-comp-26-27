"""Independent worker streams must reproduce serial parameter draws exactly."""
import pandas as pd

from portfolio_mc.config import load_config
from portfolio_mc.models.registry import build_model
from portfolio_mc.uncertainty.epistemic import run_uncertainty


def test_serial_and_parallel_parameter_draws_match(lc, market, er):
    port, data = market
    overrides = dict(lc.overrides)
    overrides.update({'uncertainty.models': ['gaussian'], 'uncertainty.n_outer': 2,
                      'uncertainty.n_inner_paths': 100, 'uncertainty.workers': 1,
                      'simulation.drift_calibration_paths': 1000})
    serial = load_config(lc.path, overrides)
    base = build_model(serial, 'gaussian').fit(data)
    a = run_uncertainty(serial, data, port, er, {'gaussian': base}, log=lambda s: None)
    overrides['uncertainty.workers'] = 2
    parallel = load_config(lc.path, overrides)
    b = run_uncertainty(parallel, data, port, er, {'gaussian': base}, log=lambda s: None)
    pd.testing.assert_frame_equal(a['draws'], b['draws'])
    pd.testing.assert_frame_equal(a['summary'], b['summary'])
