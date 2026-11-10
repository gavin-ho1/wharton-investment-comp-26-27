"""Keep finite, extreme log-return outcomes representable in saved fan/example paths."""
from types import SimpleNamespace
import numpy as np

from portfolio_mc.models.base import SimOutput
from portfolio_mc.simulation.engine import simulate_portfolio


def test_extreme_finite_wealth_is_not_overflowed_by_float32_storage(lc):
    model=SimpleNamespace(name='extreme_storage_regression',assets=['X'])
    model.stationary_moments=lambda rng:{'mean_log':np.array([2.]),'var_log':np.array([0.]),
        'mean_gross':np.exp([2.]),'se_mean_gross':np.array([0.])}
    model.simulate=lambda n,t,rng,start:SimOutput(np.full((n,t,1),2.))
    r=simulate_portfolio(model,lc,np.array([1.,0.]),None,n_paths=100,
                         modes=['model_own_drift'],policies=['annual'])[('model_own_drift','annual')]
    assert r.terminal.min()>np.finfo(np.float32).max
    assert np.isfinite(r.fan).all() and np.isfinite(r.examples).all()
