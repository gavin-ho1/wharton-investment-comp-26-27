"""Audit regressions: period units, strict config and fractional lot metadata."""
import ast,importlib.util
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import pytest
from test_event_replay import Replay,module

ROOT=Path(__file__).parent

@pytest.fixture(params=['hrc_strategy','hrc_strategy_funded'])
def variant(request):return ROOT/request.param


def test_daily_observation_count_uses_daily_moments_in_jorion(variant):
    tree=ast.parse((variant/'portfolio.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='annual_bayes_stein')
    bs=module('_actual_bs_'+variant.name,variant/'bs_math.py');ns={'bs':bs}
    exec(compile(ast.Module(body=[function],type_ignores=[]),'annual_bs_wrapper','exec'),ns)
    p=NS(annual_bayes_stein=ns['annual_bayes_stein'],bs=bs)
    mu=pd.Series([.08,.11,.07,.12,.09],index=list('abcde'))
    cov=pd.DataFrame(np.eye(5)*.04+np.ones((5,5))*.01,index=mu.index,columns=mu.index)
    T=605;td=252;N=5
    shrunk,target,phi=p.annual_bayes_stein(mu,cov,T,td,'jorion')
    inv=np.linalg.inv(cov.to_numpy()/td*T/(T-N-2));m=mu.to_numpy()/td;one=np.ones(N)
    m0=one@inv@m/(one@inv@one);d=m-m0
    expected=(N+2)/(N+2+T*(d@inv@d))
    assert phi==pytest.approx(expected)
    assert target==pytest.approx(m0*td)
    assert np.allclose(shrunk,(1-expected)*mu+expected*target)
    wrong=p.bs.bayes_stein(mu,cov,T,'jorion')[2]
    assert phi>wrong


@pytest.mark.parametrize('group,key,value',[('allocation','equilibrium_return_min',1.),
    ('allocation','correlation_step',0.),('ranking','winsor_lower',.995),
    ('ranking','fundamental_clip',-1),('allocation','risk_aversion',0.),
    ('runtime','step_budget_seconds',True),('runtime','step_budget_seconds','45'),
    ('execution','max_negative_cash',-1.),('execution','formation_deadline_minutes_before_close',0)])
def test_invalid_parameter_cannot_silently_change_model(variant,group,key,value):
    cfg=deepcopy(module('_release_cfg_'+variant.name,variant/'strategy_config.py').CONFIG)
    cfg[group][key]=value
    validator=module('_release_validator_'+variant.name,variant/'config_validation.py')
    with pytest.raises(ValueError):validator.validate_config(cfg)


def test_unknown_view_name_fails_before_long_screen(variant):
    cfg=deepcopy(module('_release_cfg_views_'+variant.name,variant/'strategy_config.py').CONFIG)
    cfg['allocation']['views'][0][1]='Misspelled sleeve'
    validator=module('_release_viewcheck_'+variant.name,variant/'config_validation.py')
    with pytest.raises(ValueError,match='known sleeve'):validator.validate_config(cfg)


def test_infeasible_sector_starts_never_return_nan(variant):
    e=module('_sector_start_'+variant.name,variant/'ep_math.py')
    with pytest.raises(ValueError,match='Infeasible'):e.feasible_start([(.1,.2),(.1,.2)])
    w=e.feasible_start([(.1,.5),(.2,.5)])
    assert np.isfinite(w).all() and w.sum()==pytest.approx(1.)


def test_nonfinite_correlation_is_explicit_not_a_none_model(variant,monkeypatch):
    e=module('_corr_error_'+variant.name,variant/'ep_math.py')
    cfg=deepcopy(module('_corr_cfg_'+variant.name,variant/'strategy_config.py').CONFIG)
    cfg['allocation']['correlation_paths']=4
    monkeypatch.setattr(e,'_recolour',lambda *args,**kwargs:np.ones((4,2)))
    monkeypatch.setattr(e,'simulate_days',lambda *args,**kwargs:iter([np.zeros((4,2))]))
    with pytest.warns(RuntimeWarning):
        with pytest.raises(RuntimeError,match='Nonfinite annual correlation'):
            e.calibrate_correlation({'Z':np.ones((4,2))},np.eye(2),settings=cfg)


def test_fractional_override_changes_only_lot_metadata_and_is_applied_to_all_entries():
    e=module('_lot_override',ROOT/'hrc_strategy/execution.py');calls=[]
    old=NS(description='US equity',quote_currency='USD',contract_multiplier=1.,
        minimum_price_variation=.01,market_ticker='',minimum_order_size=None,price_magnifier=1.,strike_multiplier=1.)
    entries=[NS(key=NS(symbol='[*]'),value=old),NS(key=NS(symbol='SPECIAL'),value=old)]
    db=NS(get_symbol_properties_list=lambda market,kind:entries,
          set_entry=lambda market,key,kind,new:(calls.append((market,key,kind,new)) or True))
    e.configure_equity_lot_size(db,lambda *args:args,'usa','equity',.000001)
    assert [call[1] for call in calls]==[None,'SPECIAL']
    for market,key,kind,args in calls:
        assert args==('US equity','USD',1.,.01,.000001,'',None,1.,1.)
    with pytest.raises(RuntimeError,match='No US equity'):
        e.configure_equity_lot_size(NS(get_symbol_properties_list=lambda *args:[]),tuple,'usa','equity',.000001)


def test_fractional_current_holding_is_fully_sold_not_truncated_to_zero():
    r=Replay('hrc_strategy');a=r.a;a.portfolio['A'].quantity=.125;a.pending={'SPY':1.}
    r.tick('2018-05-29 10:00',{'SPY':100.,'A':100.})
    assert r.orders[0]==('A',-.125)
    assert a.portfolio['A'].quantity==0
    assert a.cfg['execution']['cash_buffer']==.02
    assert a.cfg['execution']['fee_bps']==a.cfg['execution']['slippage_bps']==5.


def test_decimal_grid_deltas_do_not_create_floating_dust_order():
    e=module('_lot_deltas',ROOT/'hrc_strategy/execution.py')
    assert e.trade_deltas({'A':.3},{'A':.1})==[('A',.2)]
    assert e.trade_deltas({'A':.123456},{'A':.123456})==[]



def test_release_check_rejects_missing_or_mixed_runtime_modules_at_startup(variant):
    e=module('_release_protocol_'+variant.name,variant/'execution.py')
    release=e.RELEASE_ID
    modules=[NS(__name__='thematic',RELEASE_ID=release),NS(__name__='portfolio',RELEASE_ID=release)]
    e.validate_release_modules(release,modules)
    modules[0].RELEASE_ID='old-source'
    with pytest.raises(RuntimeError,match='thematic.py has old-source'):e.validate_release_modules(release,modules)
    del modules[0].RELEASE_ID
    with pytest.raises(RuntimeError,match='thematic.py has no RELEASE_ID'):e.validate_release_modules(release,modules)
    for name in ['main','execution','selection_engine','thematic','portfolio','ep_math','config_validation','performance','strategy_config']:
        tree=ast.parse((variant/(name+'.py')).read_text())
        statement=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RELEASE_ID' for t in n.targets))
        assert ast.literal_eval(statement.value)==release


def test_cash_only_start_before_first_formation_is_rejected_up_front(variant):
    cfg=deepcopy(module('_earlier_start_cfg_'+variant.name,variant/'strategy_config.py').CONFIG)
    cfg['start_date']='2016-10-28'
    validator=module('_earlier_start_validator_'+variant.name,variant/'config_validation.py')
    with pytest.raises(ValueError,match=r'decision_dates\[0\] must equal start_date'):validator.validate_config(cfg)
