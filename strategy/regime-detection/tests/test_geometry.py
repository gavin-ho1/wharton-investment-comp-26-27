"""Forecast bridges, causal geometry and explicit allocation/cost accounting."""
import copy
from pathlib import Path
import numpy as np
import pytest
import yaml
from portfolio_regime.geometry import RollingGeometry,daily_bridge,rebalance,simulate_overlay,contribution_schedule
from portfolio_mc.research.geometry_forecast import SCHEMA
from portfolio_mc.config import _check


def configuration():
    cfg=yaml.safe_load((Path(__file__).parents[2]/'projections/configs/geometry_droptech_gold_6y.yaml').read_text())
    cfg['contributions']=[]  # tests simulate a few months and add contributions explicitly
    return cfg


BIL=[{'asset':'BIL','weight':1.}]
SECTORS=['Tech','Other',None]


def no_extra(rows):
    return {'names':[],'beta':np.zeros(0),'alpha':np.zeros(0),'resid':np.zeros((rows,0)),'asset_sectors':SECTORS}


def test_strict_config():
    cfg=configuration();_check(cfg,SCHEMA,'')
    for key in cfg:
        bad=copy.deepcopy(cfg);bad.pop(key)
        with pytest.raises(ValueError):_check(bad,SCHEMA,'')
    with pytest.raises(ValueError):_check({**cfg,'typo':0},SCHEMA,'')


def test_joint_daily_bridge_preserves_every_monthly_asset_return():
    rng=np.random.default_rng(1);history=rng.normal(0,.02,(500,5));month=rng.normal(0,.1,(4,5))
    actual=daily_bridge(month,history,np.array([3,12,73,105]),21)
    np.testing.assert_allclose(actual.sum(axis=1),month,atol=1e-14)
    # Cross-asset daily residual relationships come from the same historical block.
    centered=history[3:24]-history[3:24].mean(axis=0)
    np.testing.assert_allclose(actual[0]-month[0]/21,centered,atol=1e-14)


def test_rolling_score_and_quantiles_match_full_production_definition():
    cfg=configuration()['geometry'];rng=np.random.default_rng(2)
    history=rng.normal(0,.01,(350,4));rolling=RollingGeometry(history[:312],1,cfg)
    off=False
    for i in range(312,350):
        x=history[i-312:i]
        scores=[.5*np.log(np.maximum(np.linalg.eigvalsh(np.corrcoef(x[j:j+60].T)),1e-8)).mean() for j in range(253)]
        np.testing.assert_allclose(rolling.scores[0],scores,atol=1e-12)
        enter,exit=np.quantile(scores[:-1],[.15,.35])
        expected=scores[-1]<exit if off else scores[-1]<=enter
        off=bool(rolling.review(np.array([off]))[0]);assert off==expected
        rolling.advance(history[i:i+1])


def test_cash_not_charged_as_a_traded_security_and_all_cash_exit():
    h=np.array([[0.,0.,100.]])
    target=np.array([[.5,.0,.5]])
    result,cost,traded=rebalance(h,target,.01,1e-12,100)
    assert cost[0]==pytest.approx(.01*traded[0])
    assert cost[0]==pytest.approx(.5/1.005)
    assert result.sum()==pytest.approx(100-cost[0])
    h2,c2,_=rebalance(result,np.array([[0.,0.,1.]]),.01,1e-12,100)
    assert h2[0,0]==0 and h2[0,1]==0 and h2[0,2]==pytest.approx(result.sum()-c2[0])


def test_geometry_never_uses_the_simulators_latent_regime_or_future_month():
    cfg=configuration();cfg.update(days_per_month=5,initial_wealth=100.,fee_bps=0.,slippage_bps=0.,
        terminal_liquidation_cost=False,parking_annual_return=0.,cash_annual_return=0.)
    cfg['geometry'].update(window=5,reference_windows=5)
    cfg['cases']=[{'name':'annual_control','kind':'control','retention':1.,'parking':BIL,'drop_sectors':[]},
        {'name':'raw_geometry_35','kind':'geometry','retention':.35,'parking':BIL,'drop_sectors':[]},
        {'name':'SPY_buy_and_hold','kind':'benchmark','retention':1.,'parking':BIL,'drop_sectors':[]}]
    rng=np.random.default_rng(3);hist=rng.normal(0,.01,(100,3));monthly=rng.normal(0,.03,(2,3,3))
    matrix=np.array([[1.,0.],[0.,1.],[0.,0.]])
    args=(hist,hist[-10:]@matrix,False,matrix,np.array([.7,.3,0.]),2)
    a=simulate_overlay(monthly,*args,np.random.default_rng(4),cfg,no_extra(100))
    changed=monthly.copy();changed[:,2]+=1
    b=simulate_overlay(changed,*args,np.random.default_rng(4),cfg,no_extra(100))
    np.testing.assert_allclose(a['wealth'][:,:,:3],b['wealth'][:,:,:3])
    # Buy-and-hold benchmark exactly preserves the original monthly-model endpoints.
    expected=100*np.exp(monthly[:,:,2].cumsum(axis=1))
    np.testing.assert_allclose(a['wealth'][2,:,1:],expected,rtol=1e-12)


def test_zero_retention_risk_off_has_only_parking_and_cash():
    cfg=configuration();cfg.update(days_per_month=5,initial_wealth=100.,fee_bps=0.,slippage_bps=0.,
        terminal_liquidation_cost=False,parking_annual_return=0.,cash_annual_return=0.)
    cfg['geometry'].update(window=5,reference_windows=5)
    cfg['cases']=[{'name':'raw','kind':'geometry','retention':0.,'parking':BIL,'drop_sectors':[]}]
    rng=np.random.default_rng(5);hist=rng.normal(0,.01,(100,3));matrix=np.array([[1.,0.],[0.,1.],[0.,0.]])
    result=simulate_overlay(np.full((2,1,3),.3),hist,hist[-10:]@matrix,True,matrix,
        np.array([.7,.3,0.]),2,np.random.default_rng(6),cfg,no_extra(100))
    np.testing.assert_allclose(result['wealth'],100.)
    assert (result['mean_equity_weight']==0).all()


@pytest.mark.parametrize('flows',[
    [{'month':0,'amount':150000}],
    [{'month':3,'amount':150000}],
    [{'month':True,'amount':150000}],
    [{'month':1,'amount':-1}],
    [{'month':1,'amount':float('nan')}],
    [{'month':1,'amount':1,'typo':1}],
    [{'month':1,'amount':1},{'month':1,'amount':2}],
])
def test_invalid_funding_fails_before_simulation(flows):
    with pytest.raises(ValueError):contribution_schedule(flows,2)


def test_funding_timing_and_time_weighted_drawdown_exclude_the_deposit():
    cfg=configuration();cfg.update(days_per_month=5,initial_wealth=100.,fee_bps=0.,slippage_bps=0.,
        terminal_liquidation_cost=False,parking_annual_return=0.,cash_annual_return=0.,
        contributions=[{'month':1,'amount':150.}])
    cfg['geometry'].update(window=5,reference_windows=5)
    cfg['cases']=[{'name':'benchmark','kind':'benchmark','retention':1.,'parking':BIL,'drop_sectors':[]}]
    rng=np.random.default_rng(7);hist=rng.normal(0,.001,(100,3));matrix=np.array([[1.,0.],[0.,1.],[0.,0.]])
    monthly=np.zeros((2,2,3));monthly[:,:,2]=-.1
    args=(hist,hist[-10:]@matrix,False,matrix,np.array([.7,.3,0.]),2)
    funded=simulate_overlay(monthly,*args,np.random.default_rng(8),cfg,no_extra(100))
    unfunded_cfg={**cfg,'contributions':[]}
    unfunded=simulate_overlay(monthly,*args,np.random.default_rng(8),unfunded_cfg,no_extra(100))
    np.testing.assert_allclose(funded['wealth'][0,:,1],100*np.exp(-.1)+150,rtol=1e-12)
    np.testing.assert_allclose(funded['wealth'][0,:,2],100*np.exp(-.2)+150*np.exp(-.1),rtol=1e-12)
    np.testing.assert_allclose(funded['monthly_twr'],np.exp(-.1)-1,atol=1e-12)
    np.testing.assert_allclose(funded['monthly_twr'],unfunded['monthly_twr'],atol=1e-12)
    np.testing.assert_allclose(funded['drawdown'],unfunded['drawdown'],atol=1e-12)
    assert (funded['wealth'][0,:,-1]>100).all()
    assert (funded['drawdown']>=1-np.exp(-.2)-1e-12).all()


def test_deposit_investment_costs_are_charged_and_not_counted_as_returns():
    cfg=configuration();cfg.update(days_per_month=5,initial_wealth=100.,fee_bps=5.,slippage_bps=5.,
        terminal_liquidation_cost=False,parking_annual_return=0.,cash_annual_return=0.,
        contributions=[{'month':1,'amount':150.}])
    cfg['geometry'].update(window=5,reference_windows=5)
    cfg['cases']=[{'name':'benchmark','kind':'benchmark','retention':1.,'parking':BIL,'drop_sectors':[]}]
    rng=np.random.default_rng(9);hist=rng.normal(0,.001,(100,3));matrix=np.array([[1.,0.],[0.,1.],[0.,0.]])
    result=simulate_overlay(np.zeros((2,1,3)),hist,hist[-10:]@matrix,False,matrix,
        np.array([.7,.3,0.]),2,np.random.default_rng(10),cfg,no_extra(100))
    expected=250/1.001
    np.testing.assert_allclose(result['wealth'][0,:,-1],expected,rtol=1e-12)
    np.testing.assert_allclose(result['costs'][0],250-expected,atol=1e-12)
    np.testing.assert_allclose(result['monthly_twr'][0,:,0],(expected-150)/100-1,atol=1e-12)


def test_risk_off_parking_mix_and_extra_asset_follow_alpha_beta_and_same_day_residual():
    cfg=configuration();cfg.update(days_per_month=5,initial_wealth=100.,fee_bps=0.,slippage_bps=0.,
        terminal_liquidation_cost=False,parking_annual_return=0.,cash_annual_return=0.,cash_buffer=0.)
    cfg['geometry'].update(window=5,reference_windows=5)
    cfg['cases']=[{'name':'raw','kind':'geometry','retention':0.,
                   'parking':[{'asset':'BIL','weight':.5},{'asset':'GLD','weight':.5}],'drop_sectors':[]}]
    hist=np.random.default_rng(13).normal(0,.01,(100,3));hist[:,2]=0.  # benchmark bridge residual is zero
    matrix=np.array([[1.,0.],[0.,1.],[0.,0.]])
    resid=np.full((100,1),.001);extra={'names':['GLD'],'beta':np.array([2.]),'alpha':np.array([.0005]),'resid':resid,'asset_sectors':SECTORS}
    monthly=np.zeros((2,1,3));monthly[:,0,2]=.05  # benchmark +1% log per simulated day
    result=simulate_overlay(monthly,hist,hist[-10:]@matrix,True,matrix,np.array([.7,.3,0.]),2,
        np.random.default_rng(11),cfg,extra)
    gold=50*np.exp(5*(.0005+2*.01+.001))
    np.testing.assert_allclose(result['wealth'][0,:,-1],50+gold,rtol=1e-12)


def test_parking_mix_must_be_explicit_and_sum_to_one():
    cfg=configuration();cfg['geometry'].update(window=5,reference_windows=5)
    hist=np.random.default_rng(14).normal(0,.01,(100,3));matrix=np.array([[1.,0.],[0.,1.],[0.,0.]])
    for bad in [[{'asset':'BIL','weight':.6}],[{'asset':'XYZ','weight':1.}],
                [{'asset':'BIL','weight':.5},{'asset':'BIL','weight':.5}]]:
        cfg['cases']=[{'name':'raw','kind':'geometry','retention':.35,'parking':bad,'drop_sectors':[]}]
        with pytest.raises(ValueError):
            simulate_overlay(np.zeros((2,1,3)),hist,hist[-10:]@matrix,True,matrix,np.array([.7,.3,0.]),2,
                np.random.default_rng(12),cfg,no_extra(100))


def test_drop_sector_then_scale_keeps_retention_and_never_scales_up():
    from portfolio_regime.geometry import risk_off_baskets
    w=np.array([.6,.4,0.])
    case=lambda d,r=.35:{'name':'c','kind':'geometry','retention':r,'parking':BIL,'drop_sectors':d}
    a,b,c=risk_off_baskets([case([]),case(['Tech']),case(['Tech'],.5)],w,SECTORS)
    np.testing.assert_allclose(a,[.21,.14,0.]);np.testing.assert_allclose(b,[0.,.35,0.])
    np.testing.assert_allclose(c,[0.,.4,0.])  # only 40% left after dropping tech: not scaled up
    with pytest.raises(ValueError):risk_off_baskets([case(['Nope'])],w,SECTORS)
    with pytest.raises(ValueError):risk_off_baskets([{**case(['Tech']),'kind':'fixed'}],w,SECTORS)
