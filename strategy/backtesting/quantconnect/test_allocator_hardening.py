"""Audited allocator failure modes: explicit stops rather than crashes/NaN models."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).parent/'strategy'))
import ep_math as ep
from strategy_config import CONFIG
from config_validation import validate_config
from copy import deepcopy


def test_all_failed_EP_starts_return_explicit_failure(monkeypatch):
    monkeypatch.setattr(ep,'minimize',lambda *a,**k:SimpleNamespace(success=False))
    assert ep.max_sharpe(np.array([.08,.1]),np.eye(2)*.04,.02,[(.1,.9),(.1,.9)]) is None


def test_collinear_residuals_do_not_crash_cholesky():
    rng=np.random.default_rng(1);x=rng.normal(size=1000)
    z=np.column_stack([x,x,rng.normal(size=1000)])
    assert np.isfinite(ep._recolour(z,np.eye(3),settings=CONFIG)).all()


def test_deterministic_infeasible_view_fails_before_dual_optimizer():
    scenarios=pd.DataFrame({'Tech':[.1,.2,.3],'Market':[.1,.2,.3]})
    eq,b,ineq,bi=ep.views_to_constraints(scenarios,[['rel>=','Tech','Market',.1]],settings=CONFIG)
    with pytest.raises(ValueError,match='outside scenario support|deterministic'):
        ep.entropy_pooling(np.full(3,1/3),eq,b,ineq,bi)


def test_redundant_constant_view_keeps_prior_instead_of_NaN():
    p=np.full(3,1/3)
    q,result=ep.entropy_pooling(p,np.zeros((0,3)),np.array([]),np.ones((1,3)),-np.array([-2.]))
    assert result is None and np.array_equal(q,p)


@pytest.mark.parametrize('key,value',[('bates_years',0),('sector_paths',True),('bates_paths',2.5),('garch_max_iterations',-1)])
def test_invalid_long_run_settings_fail_during_config_validation(key,value):
    cfg=deepcopy(CONFIG);cfg['allocation'][key]=value
    with pytest.raises(ValueError,match=key):validate_config(cfg)


def test_runtime_checks_before_screen_do_not_require_injected_module_settings(monkeypatch):
    from portfolio import validate_allocator_runtime
    for name in ['CORRELATION_EIGENVALUE_FLOOR','PERIODS_PER_YEAR','TRADING_DAYS','N_PATHS',
                 'CHUNK','SEED','DRIFT','EQUITY_RISK_PREMIUM','MAX_PERSISTENCE','GARCH_MAX_ITERATIONS']:
        monkeypatch.delattr(ep,name,raising=False)
    validate_allocator_runtime(CONFIG)


def test_old_EP_helper_is_rejected_before_historical_work(monkeypatch):
    from portfolio import validate_allocator_runtime
    monkeypatch.setattr(ep,'_nearest_corr',lambda C:C)
    with pytest.raises(RuntimeError,match='Stale/incompatible ep_math.py: _nearest_corr'):
        validate_allocator_runtime(CONFIG)


def test_EP_has_no_undeclared_configuration_globals():
    import ast
    tree=ast.parse((Path(__file__).parent/'strategy/ep_math.py').read_text())
    configured={'CORRELATION_EIGENVALUE_FLOOR','PERIODS_PER_YEAR','TRADING_DAYS','N_PATHS',
                'CHUNK','SEED','DRIFT','EQUITY_RISK_PREMIUM','MAX_PERSISTENCE','GARCH_MAX_ITERATIONS'}
    assert not {n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}&configured
