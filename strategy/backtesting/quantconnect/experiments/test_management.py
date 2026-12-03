"""Meaningful fault, lag, scheduling, accounting and flat-package regression checks."""
import ast,importlib.util,json,sys,zipfile,hashlib
from copy import deepcopy
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'source'))
sys.path.insert(0,str(ROOT.parents[2]/'regime-detection/src/portfolio_regime'))
from experiment_config import EXPERIMENT
from management import ManagementController,validate_experiment,MODES
from risk_math import portfolio_volatility,volatility_scale,fit_hmm_last_probability,geometry_log_volume,geometry_measure,regime_scale

class Symbol(str):
    @property
    def value(self):return str(self)
    @property
    def id(self):return str(self)


def config(name):
    c=deepcopy(EXPERIMENT);q,r=MODES[name];c.update(name=name,quarterly_rebalance=q,risk_method=r);return c


def manager(name='annual_control'):
    cfg=config(name);market=Symbol('SPY');a=NS(market=market,cfg={'trading_days_per_year':252,'end_date':'2026-10-30'},pending=None,
        _formation_work=None,set_runtime_statistic=lambda *args:None)
    def history(symbols,n,cutoff):
        idx=pd.bdate_range(end=pd.Timestamp(cutoff)-pd.Timedelta(days=1),periods=n)
        rng=np.random.default_rng(12)
        return {s:pd.Series(100*np.exp(np.cumsum(rng.normal(.0002,.01,n))),index=idx) for s in symbols}
    signals={t:Symbol(t) for t in cfg['geometry_tickers']}
    m=ManagementController(a,cfg,history,Symbol('BIL'),signals)
    return a,m


@pytest.mark.parametrize('name',MODES)
def test_all_frozen_configs_are_explicit_and_valid(name):assert validate_experiment(config(name))

@pytest.mark.parametrize('fault',['missing','unknown','nan','boolean','order','mode'])
def test_strict_configuration_rejects_mistakes(fault):
    c=config('hmm')
    if fault=='missing':del c['hmm_tolerance']
    elif fault=='unknown':c['typo']=1
    elif fault=='nan':c['target_volatility']=float('nan')
    elif fault=='boolean':c['volatility_window']=True
    elif fault=='order':c['hmm_exit_probability']=.9
    else:c['quarterly_rebalance']=True
    with pytest.raises(ValueError):validate_experiment(c)


def test_portfolio_covariance_is_used_not_average_asset_volatility():
    rng=np.random.default_rng(3);x=rng.normal(0,.01,1000)
    returns=np.column_stack([x,-x]);vol=portfolio_volatility(returns,[.5,.5],252)
    assert vol<1e-12
    c=config('volatility');assert volatility_scale(.20,c)==pytest.approx(.6)
    assert volatility_scale(.01,c)==1 and volatility_scale(5.,c)==c['minimum_risk_scale']


def test_annual_control_exactly_preserves_base_weights_and_never_extra_rebalances():
    a,m=manager();weights={Symbol('A'):.7,Symbol('SPY'):.3}
    assert m.annual_targets(weights,date(2016,10,31))==weights
    for d,n in [(date(2017,1,31),date(2017,2,1)),(date(2017,4,28),date(2017,5,1))]:m.after_close(d,n)
    assert a.pending is None and m.extra_submitted==0


def test_quarterly_existing_targets_only_and_next_session_execution_is_queued():
    a,m=manager('quarterly');w={Symbol('A'):.7,Symbol('SPY'):.3};m.annual_targets(w,date(2016,10,31))
    m.after_close(date(2017,1,30),date(2017,1,31));assert a.pending is None
    m.after_close(date(2017,1,31),date(2017,2,1));assert a.pending==w
    assert a.pending_kind=='quarterly' and a.formation_date==date(2017,1,31)
    a.pending=None;m.after_close(date(2017,2,28),date(2017,3,1));assert a.pending is None


def test_monthly_review_does_not_overwrite_pending_annual_targets():
    a,m=manager('quarterly');m.base_weights={Symbol('A'):1.};a.pending={'annual':1.}
    m.after_close(date(2017,10,31),date(2017,11,1));assert a.pending=={'annual':1.}


def test_last_requested_close_does_not_queue_unexecutable_new_orders():
    a,m=manager('quarterly');m.base_weights={Symbol('A'):1.}
    m.after_close(date(2026,10,30),date(2026,11,2));assert a.pending is None


def test_risk_reduction_preserves_ratios_sums_to_one_and_parks_in_bill_etf():
    a,m=manager('volatility');m.base_weights={Symbol('A'):.6,Symbol('SPY'):.4};m.scale=.6
    w=m.weights();assert w[Symbol('A')]/w[Symbol('SPY')]==pytest.approx(1.5)
    assert w[Symbol('BIL')]==pytest.approx(.4) and sum(w.values())==pytest.approx(1.)
    # The shared execution helper applies the unchanged 2% buffer to these weights.
    assert sum(w[s]*.98 for s in w if s!='BIL')==pytest.approx(.588)


def test_delisted_source_is_never_rebought_and_no_new_stock_is_selected():
    a,m=manager('quarterly');m.base_weights={Symbol('DEAD'):.2,Symbol('SPY'):.8}
    a.pending=dict(m.base_weights);m.retire(Symbol('DEAD'),pd.Timestamp('2017-01-02'))
    assert Symbol('DEAD') not in m.weights() and Symbol('DEAD') not in a.pending
    assert m.weights()[Symbol('BIL')]==.2 and sum(a.pending.values())==1


def test_identity_migration_updates_future_rebalance_book_and_pending_targets():
    a,m=manager('quarterly');old=Symbol('DV old');new=Symbol('CVSA new')
    m.base_weights={old:.2,Symbol('SPY'):.8};a.pending=dict(m.base_weights)
    m.migrate(old,new)
    assert old not in m.base_weights and old not in a.pending and m.weights()[new]==.2


def test_current_or_future_price_history_is_rejected_not_silently_used():
    a,m=manager('volatility');m.base_weights={a.market:1.}
    def future(symbols,n,cutoff):
        return {s:pd.Series(np.arange(n)+100.,index=pd.bdate_range(end=pd.Timestamp(cutoff)+pd.Timedelta(days=10),periods=n)) for s in symbols}
    m.history=future
    with pytest.raises(RuntimeError,match='future history'):m._review(date(2017,1,31))


def test_missing_price_panel_fails_instead_of_dropping_worst_stock():
    a,m=manager('volatility');m.base_weights={a.market:.5,Symbol('A'):.5};original=m.history
    def missing(symbols,n,cutoff):
        out=original(symbols,n,cutoff);out[Symbol('A')].iloc[-3]=np.nan;return out
    m.history=missing
    with pytest.raises(RuntimeError,match='corrupted'):m._review(date(2017,1,31))


def test_hmm_filters_latest_probability_and_is_deterministic():
    c=config('hmm');c['hmm_observations']=504
    rng=np.random.default_rng(54);x=np.r_[rng.normal(.0002,.005,350),rng.normal(-.001,.035,154)]
    p,fit=fit_hmm_last_probability(x,c);p2,fit2=fit_hmm_last_probability(x.copy(),c)
    assert .7<p<=1 and p==p2 and fit==fit2
    assert fit['iterations']<=c['hmm_max_iterations']
    assert all(abs(sum(row)-1)<1e-10 for row in fit['transition'])


def test_hmm_failure_is_explicit_and_not_risk_on_fallback():
    c=config('hmm');c['hmm_observations']=504;c['hmm_max_iterations']=2
    with pytest.raises(RuntimeError,match='converge'):
        fit_hmm_last_probability(np.random.default_rng(5).normal(0,.02,504),c)
    with pytest.raises(ValueError):fit_hmm_last_probability(np.zeros(504),c)


def test_geometry_detects_dependence_and_is_sign_direction_agnostic():
    rng=np.random.default_rng(7);x=rng.normal(0,1,(1000,9));shared=rng.normal(0,1,(1000,1))
    independent=geometry_log_volume(x,1e-8);dependent=geometry_log_volume(shared+.001*x,1e-8)
    assert dependent<independent-20
    assert geometry_log_volume(-x,1e-8)==pytest.approx(independent)
    assert np.isfinite(geometry_log_volume(np.repeat(shared,9,axis=1),1e-8))


def test_geometry_thresholds_exclude_current_window_and_have_fixed_dimension():
    c=config('geometry');rng=np.random.default_rng(3);x=rng.normal(0,.01,(312,9))
    score,enter,exit=geometry_measure(x,c,expected_dimension=9)
    history=np.array([geometry_log_volume(x[i:i+60],1e-8) for i in range(252)])
    assert enter==pytest.approx(np.quantile(history,.15)/9) and exit==pytest.approx(np.quantile(history,.35)/9)
    assert score==pytest.approx(geometry_log_volume(x[-60:],1e-8)/9)
    with pytest.raises(ValueError):geometry_measure(x[:,:8],c,expected_dimension=9)


def test_regime_hysteresis_reduces_whipsaw_without_looking_ahead():
    c=config('hmm');off=False
    expected=[1.,.35,.35,1.]
    for p,want in zip([.6,.8,.5,.2],expected):
        scale,off=regime_scale(p,.7,.3,off,'hmm',c);assert scale==want
    c=config('geometry');scale,off=regime_scale(-10.,-9.,-7.,False,'geometry',c);assert off and scale==.35
    scale,off=regime_scale(-8.,-9.,-7.,off,'geometry',c);assert off
    scale,off=regime_scale(-6.,-9.,-7.,off,'geometry',c);assert not off


def production_ablation_module():
    # Flat QC projects have their own module namespace. Isolate that namespace
    # from the older comparison project's generic execution/performance imports.
    from test_event_replay import module
    saved={key:sys.modules[key] for key in ['execution','performance','shadow_ledger'] if key in sys.modules}
    try:
        sys.modules['execution']=module('_ablation_exact_execution',ROOT.parent/'hrc_strategy/execution.py')
        sys.modules['performance']=module('_ablation_exact_performance',ROOT.parent/'hrc_strategy/performance.py')
        sys.modules['shadow_ledger']=module('_ablation_exact_ledger',ROOT/'source/shadow_ledger.py')
        return module('_ablation_exact_controller',ROOT/'source/ablation.py')
    finally:
        for key in ['execution','performance','shadow_ledger']:
            if key in saved:sys.modules[key]=saved[key]
            else:sys.modules.pop(key,None)


def combined_replay():
    sys.path.insert(0,str(ROOT.parent/'hrc_strategy'))
    sys.path.insert(0,str(ROOT.parent))
    from test_event_replay import Replay,module
    AblationController=production_ablation_module().AblationController
    from experiment_config import ABLATION
    replay=Replay('hrc_strategy');a=replay.a
    a.market=Symbol('SPY');a.clock=Symbol('QQQ')
    for h in a.portfolio.values():h.symbol=Symbol(h.symbol)
    a.securities[Symbol('BIL')]=NS(price=100.,has_data=True,is_tradable=True)
    namespace=dict(a.on_data.__func__.__globals__)
    namespace.update(EXPERIMENT=EXPERIMENT,ABLATION=ABLATION,summarize=module('_abl_perf',ROOT.parent/'hrc_strategy/performance.py').summarize)
    tree=ast.parse((ROOT/'ablation/main.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'combined_actual_callbacks','exec'),namespace)
    a.__class__=namespace['GlanceHistoricalStrategy']
    a.decisions=[date.fromisoformat(d) for d in a.cfg['decision_dates']]
    a._identity_bridges.rules=[];a._research_last_stale_age=0.;a._formation_work=None
    a.end_date=pd.Timestamp('2026-10-30');a.preflight_complete=False;a.replay_initialized=True
    replay.plots=[];a.plot=lambda *args:replay.plots.append(args)
    a._management_session_closes=lambda symbol,dates,cutoff:{}
    a.time=pd.Timestamp('2018-05-25 12:00:00')
    a.captured_allocations=[];a._allocation_capture=NS(save=a.captured_allocations.append)
    fake_a,fake_m=manager();a._ablation=AblationController(a,deepcopy(ABLATION),deepcopy(EXPERIMENT),fake_m.history,Symbol('BIL'),fake_m.signal_symbols)
    for book in a._ablation.books.values():
        book.cash=100000.;book.positions={Symbol('A'):1000.,Symbol('SPY'):1000.};book.basis={Symbol('A'):100.,Symbol('SPY'):100.};book.values=list(a.strategy_values)
    replay.native_orders={};replay.next_order_id=0
    a.transactions.get_order_by_id=lambda oid:replay.native_orders[oid]
    def market_order(symbol,quantity,**kwargs):
        replay.next_order_id+=1;oid=replay.next_order_id;replay.orders.append((symbol,quantity))
        replay.native_orders[oid]=NS(tag=kwargs['tag'])
        price=a.securities[symbol].price*(1+np.copysign(a.cfg['execution']['slippage_bps']/10000,quantity))
        fee=replay.e.fee_amount(quantity,a.securities[symbol].price,price,a.cfg['execution']['fee_bps'])
        a.portfolio.cash_book['USD'].add_amount(-quantity*price-fee);a.portfolio[symbol].quantity+=quantity
        a.portfolio[symbol].symbol=Symbol(symbol)
        a.on_order_event(NS(status='filled',symbol=Symbol(symbol),fill_price=price,fill_quantity=quantity,order_id=oid,
            order_fee=NS(value=NS(amount=fee,currency='USD'))))
        return NS(status='filled')
    a.market_order=market_order
    return replay


def seed_combined(replay):
    a=replay.a;a.formation_date=date(2018,5,25)
    a.pending=a._ablation.annual_targets({Symbol('SPY'):.5,Symbol('B'):.5},a.formation_date,{Symbol('SPY'):'Broad',Symbol('B'):'Tech'})
    replay.tick('2018-05-29 10:00',{'SPY':100.,'A':100.,'B':100.,'BIL':100.})


def test_one_shared_annual_allocation_drives_twelve_independent_books():
    r=combined_replay();seed_combined(r);a=r.a
    assert a.submitted==1 and len(a._ablation.annual_target_records)==1
    assert len(a._ablation.books)==12 and all(len(m.executions)==1 for m in a._ablation.managers.values())
    assert not a._ablation.pending_native
    control=a._ablation.books['annual_control']
    assert control.cash==pytest.approx(a.portfolio.cash)
    assert all(a.portfolio[s].quantity==pytest.approx(q) for s,q in control.positions.items())
    assert all(m.targets[0]['weights']==a._ablation.managers['annual_control'].targets[0]['weights'] for m in a._ablation.managers.values())


def test_quarterly_orders_are_virtual_and_do_not_change_native_annual_counter():
    r=combined_replay();seed_combined(r);a=r.a;initial_native_orders=len(r.orders)
    a.last_eod=date(2018,7,30);a._expected_close_date=date(2018,7,31)
    r.tick('2018-07-31 16:00',{'SPY':90.,'A':100.,'B':150.,'BIL':100.})
    assert a._ablation.contexts['quarterly'].pending is not None
    assert a._ablation.contexts['annual_control'].pending is None
    r.tick('2018-08-01 10:00',{'SPY':90.,'B':150.,'BIL':100.})
    assert len(r.orders)==initial_native_orders and a.submitted==1
    assert a._ablation.managers['quarterly'].extra_submitted==1
    assert a._ablation.books['quarterly'].positions!=a._ablation.books['annual_control'].positions


def test_native_baseline_drift_is_not_silently_accepted():
    r=combined_replay();seed_combined(r);a=r.a
    a._ablation.books['annual_control'].cash+=1.
    with pytest.raises(RuntimeError,match='mismatch'):
        r.tick('2018-05-29 16:00',{'SPY':100.,'A':100.,'B':100.,'BIL':100.})
    assert a.replay_failure=='RuntimeError'


def test_native_fee_or_fill_mismatch_is_fatal():
    r=combined_replay();seed_combined(r);a=r.a
    with pytest.raises(RuntimeError,match='Unmatched'):
        a._ablation.native_fill(NS(symbol=Symbol('SPY'),fill_quantity=1.,fill_price=100.,order_id=1,
            order_fee=NS(value=NS(amount=.05,currency='USD'))))


def test_actual_close_and_partial_window_metrics_cover_all_twelve_books():
    r=combined_replay();seed_combined(r);a=r.a
    r.tick('2018-05-29 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    a.submitted=2
    a.on_end_of_algorithm()
    assert r.stats['Replay status'].startswith('PARTIAL WINDOW')
    assert r.stats['Ablation status'].startswith('PARTIAL WINDOW')
    for name in MODES:assert 'sharpe' in json.loads(r.stats[name+' metrics'])
    assert 'SPY matched Sharpe' in r.stats
    assert a._ablation.reconciliations==1


def test_integer_split_and_cash_in_lieu_match_lean_even_with_fractional_lots():
    sys.path.insert(0,str(ROOT.parent/'hrc_strategy'))
    from shadow_ledger import ShadowBook
    execution={'max_negative_cash':.01}
    b=ShadowBook('test',100.,execution,100);s=Symbol('A');b.positions[s]=3.25;b.basis[s]=80.
    before=b.nav({s:100.});b.split(s,.5,50.,pd.Timestamp('2018-01-01'))
    assert b.positions[s]==6 and b.cash==125. and b.basis[s]==40.
    assert b.nav({s:50.})==before
    b.dividend(s,1.,pd.Timestamp('2018-01-02'));assert b.cash==131.


def test_native_delisting_settlement_scales_fees_by_each_books_own_shares():
    r=combined_replay();seed_combined(r);a=r.a;s=Symbol('B');native_qty=a.portfolio[s].quantity
    a.time=pd.Timestamp('2018-06-01');fee=native_qty*110*.0005
    a.portfolio.cash_book['USD'].add_amount(native_qty*110-fee);a.portfolio[s].quantity=0.
    a.transactions.get_order_by_id=lambda oid:NS(tag='Liquidate from delisting')
    old={name:book.cash for name,book in a._ablation.books.items()}
    quantities={name:book.positions[s] for name,book in a._ablation.books.items()}
    a.on_order_event(NS(status='filled',symbol=s,fill_price=110.,fill_quantity=-native_qty,order_id=999,
        order_fee=NS(value=NS(amount=fee,currency='USD'))))
    for name,book in a._ablation.books.items():
        assert s not in book.positions and s not in a._ablation.managers[name].base_weights
        assert book.cash-old[name]==pytest.approx(quantities[name]*110*(1-.0005))
    assert a._ablation.books['annual_control'].cash==pytest.approx(a.portfolio.cash)


@pytest.mark.parametrize('currency',['USD','',None,'EUR'])
@pytest.mark.parametrize('price',[110.,0.])
def test_native_zero_fee_delisting_accepts_null_currency_and_preserves_accounting(currency,price):
    r=combined_replay();seed_combined(r);a=r.a;s=Symbol('B');q=a.portfolio[s].quantity
    a.time=pd.Timestamp('2018-03-07');a.transactions.get_order_by_id=lambda oid:NS(tag='Liquidate from delisting')
    cash={name:book.cash for name,book in a._ablation.books.items()}
    quantities={name:book.positions[s] for name,book in a._ablation.books.items()}
    fees={name:book.fees for name,book in a._ablation.books.items()}
    a.portfolio.cash_book['USD'].add_amount(q*price);a.portfolio[s].quantity=0.
    a.on_order_event(NS(status='filled',symbol=s,fill_price=price,fill_quantity=-q,order_id=999,
        order_fee=NS(value=NS(amount=0.,currency=currency))))
    for name,book in a._ablation.books.items():
        assert s not in book.positions and s not in a._ablation.managers[name].base_weights
        assert book.cash==pytest.approx(cash[name]+quantities[name]*price)
        assert book.fees==fees[name]
    assert a._ablation.books['annual_control'].cash==pytest.approx(a.portfolio.cash)


@pytest.mark.parametrize('amount,currency,match',[(1.,'EUR','Nonzero non-USD'),
    (1.,'','Nonzero non-USD'),(1.,None,'Nonzero non-USD'),
    (float('nan'),'USD','Invalid native fee'),(float('inf'),'USD','Invalid native fee'),
    (-1.,'USD','Invalid native fee')])
def test_invalid_native_fees_fail_before_mutating_any_virtual_account(amount,currency,match):
    r=combined_replay();seed_combined(r);a=r.a
    before={name:(book.cash,dict(book.positions),book.fees) for name,book in a._ablation.books.items()}
    with pytest.raises(RuntimeError,match=match):
        a._ablation.native_fill(NS(symbol=Symbol('B'),fill_price=110.,fill_quantity=-1.,order_id=999,
            order_fee=NS(value=NS(amount=amount,currency=currency))))
    assert before=={name:(book.cash,dict(book.positions),book.fees) for name,book in a._ablation.books.items()}


def test_zero_fee_does_not_bypass_ordinary_trade_cost_reconciliation():
    r=combined_replay();seed_combined(r);a=r.a;s=Symbol('B')
    a._ablation.pending_native.append({'sid':str(s.id),'quantity':1.,'price':100.,'fee':1.})
    with pytest.raises(RuntimeError,match='disagrees'):
        a._ablation.native_fill(NS(symbol=s,fill_price=100.,fill_quantity=1.,order_id=1,
            order_fee=NS(value=NS(amount=0.,currency=''))))


def test_partial_delisting_and_zero_price_regular_trade_remain_errors():
    r=combined_replay();seed_combined(r);a=r.a;s=Symbol('B')
    a.transactions.get_order_by_id=lambda oid:NS(tag='Liquidate from delisting')
    with pytest.raises(RuntimeError,match='does not close'):
        a._ablation.native_fill(NS(symbol=s,fill_price=110.,fill_quantity=-1.,order_id=999,
            order_fee=NS(value=NS(amount=0.,currency=''))))
    a.transactions.get_order_by_id=lambda oid:NS(tag='annual')
    with pytest.raises(RuntimeError,match='Zero-price native fill outside'):
        a._ablation.native_fill(NS(symbol=s,fill_price=0.,fill_quantity=-1.,order_id=999,
            order_fee=NS(value=NS(amount=0.,currency=''))))


def test_flat_combined_project_preserves_selection_algorithms_and_original_config():
    p=ROOT/'ablation';manifest=json.loads((p/'upload_manifest.json').read_text())
    with zipfile.ZipFile(ROOT/'ablation_upload.zip') as z:
        assert len(z.namelist())==29
        for file,entry in manifest['files'].items():
            source=(p/file).read_bytes();assert z.read(file)==source
            assert entry['sha256']==hashlib.sha256(source).hexdigest() and len(source)<32000
            ast.parse(source)
    for file in ['portfolio.py','ep_math.py','bs_math.py','factor_math.py','fundamentals.py','thematic.py']:
        original=(ROOT.parent/'hrc_strategy'/file).read_text().replace('2026-11-30-identity-bridge2','2026-12-01-management1')
        assert (p/file).read_text()==original
    def cfg(path):
        return ast.literal_eval(next(n.value for n in ast.parse(path.read_text()).body
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in n.targets)))
    archived=cfg(ROOT.parent/'hrc_strategy/strategy_config.py');current=cfg(p/'strategy_config.py')
    assert current['identity_bridges']==[] and len(archived['identity_bridges'])==1
    archived.pop('identity_bridges');current.pop('identity_bridges')
    assert current==archived
    assert (p/'strategy_config.py').read_bytes()==(ROOT/'source/strategy_config.py').read_bytes()
    tree=ast.parse((p/'main.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    assert len(cls.bases)==1 and cls.bases[0].id=='QCAlgorithm'
    assert 'self.algorithm._ablation.annual_targets(base_weights' in (p/'selection_engine.py').read_text()


def test_portfolio_hmm_uses_unscaled_target_returns_not_market_or_controlled_nav(monkeypatch):
    a,m=manager('portfolio_hmm');m.base_weights={Symbol('A'):.7,a.market:.3};m.scale=.35
    rng=np.random.default_rng(90);x=pd.DataFrame({Symbol('A'):rng.normal(0,.04,504),a.market:rng.normal(0,.003,504)})
    m._panel=lambda *args:x
    seen=[]
    def fitted(values,cfg):seen.append(values);return .8,{'source':'test'}
    monkeypatch.setattr(sys.modules['management'],'fit_hmm_last_probability',fitted)
    m._review(date(2017,1,31))
    expected=np.log1p(.7*x[Symbol('A')].to_numpy()+.3*x[a.market].to_numpy())
    assert np.allclose(seen[0],expected)
    assert not np.allclose(seen[0],np.log1p(x[a.market].to_numpy()))


def test_portfolio_geometry_aggregates_actual_weighted_sector_sleeves(monkeypatch):
    a,m=manager('portfolio_geometry');A,B,C=map(Symbol,['A','B','C'])
    m.base_weights={A:.2,B:.3,C:.2,a.market:.3};m.sectors={A:'Tech',B:'Tech',C:'Health',a.market:'Broad'}
    rng=np.random.default_rng(42);x=pd.DataFrame(rng.normal(0,.01,(312,4)),columns=[A,B,C,a.market])
    m._panel=lambda *args:x;seen=[]
    def measured(matrix,cfg,expected_dimension):
        seen.append(matrix);assert expected_dimension==3;return -.1,-.2,-.05
    monkeypatch.setattr(sys.modules['management'],'geometry_measure',measured)
    m._review(date(2017,1,31))
    assert seen[0].shape==(312,3)
    assert np.allclose(seen[0][:,0],(.2*x[A]+.3*x[B])/.5)
    assert m.decisions[-1]['dimensions']==3


def test_source_cache_reuses_annual_prices_without_new_history_requests():
    r=combined_replay();a=r.a
    idx=pd.bdate_range(end='2018-05-24',periods=506)
    prices={Symbol('B'):pd.Series(np.arange(506)+100.,index=idx),a.market:pd.Series(np.arange(506)+100.,index=idx)}
    a._ablation.seed_price_history(prices,date(2018,5,25))
    def forbidden(*args):raise AssertionError('Annual history should have been reused')
    a._ablation.history_source=forbidden
    out=a._ablation.history([Symbol('B'),a.market],505,date(2018,5,25))
    assert len(out[Symbol('B')])==506 and a._ablation.history_requests==0
    a._ablation.history([a.market,Symbol('B')],505,date(2018,5,25))


def test_cached_risk_history_never_exposes_decision_day_and_migrates_identity():
    r=combined_replay();a=r.a;old,new=Symbol('OLD'),Symbol('NEW')
    idx=pd.bdate_range(end='2026-02-24',periods=506);s=pd.Series(np.arange(506)+100.,index=idx)
    a._ablation.seed_price_history({old:s,a.market:s},date(2026,2,25))
    out=a._ablation.history([old,a.market],504,date(2026,2,24))
    assert all(d.date()<date(2026,2,24) for d in out[old].index)
    a._ablation.migrate(old,new,pd.Timestamp('2026-02-24 10:00'))
    assert old not in a._ablation.price_cache and new in a._ablation.price_cache


def test_explicit_free_chart_quota_is_respected_and_wrong_settings_fail():
    from experiment_config import ABLATION
    validate=production_ablation_module().validate_ablation
    assert len(ABLATION['plot_books'])+1<=10
    c=deepcopy(ABLATION);c['plot_books']=[b['name'] for b in c['books']]
    with pytest.raises(ValueError,match='quota'):validate(c,EXPERIMENT)
    c=deepcopy(ABLATION);c['plot_risk_scales']=True
    with pytest.raises(ValueError,match='quota'):validate(c,EXPERIMENT)


def test_recorded_native_fee_contract_uses_slipped_fill_prices():
    # AJG round trip from user's native 13282369df8bb8cf567f680f383abd49 export.
    q=304.473902;buy=48.30414;sell=63.70813
    assert q*(buy+sell)*.0005==pytest.approx(17.052406459389,abs=1e-10)


def test_partial_final_close_discloses_unexecuted_future_decisions():
    r=combined_replay();seed_combined(r);a=r.a
    r.tick('2018-05-29 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    ctx=a._ablation.contexts['quarterly'];ctx.pending={Symbol('SPY'):1.};ctx.formation_date=a.time.date()
    results=a._ablation.finish(True,'PARTIAL WINDOW — requested end not reached')
    assert 'annual_control' in results and r.stats['Ablation unexecuted final decisions']=='quarterly'


def test_probe_remains_a_single_managed_algorithm_and_exercises_same_controller():
    s=(ROOT/'native_probe.py').read_text();tree=ast.parse(s)
    algorithms=[n for n in tree.body if isinstance(n,ast.ClassDef) and any(isinstance(b,ast.Name) and b.id=='QCAlgorithm' for b in n.bases)]
    assert len(algorithms)==1 and len(algorithms[0].bases)==1
    assert 'self._ablation.annual_targets' in s and 'self._ablation.close' in s
    assert 'self.add_universe' not in s


def test_all_books_and_native_wait_for_one_common_execution_bar():
    r=combined_replay();a=r.a;a.formation_date=date(2018,5,25)
    a.pending=a._ablation.annual_targets({Symbol('SPY'):.5,Symbol('B'):.5},a.formation_date,
        {Symbol('SPY'):'Broad',Symbol('B'):'Tech'})
    r.tick('2018-05-29 10:00',{'SPY':100.,'A':100.,'B':100.})
    assert not r.orders and a.pending is not None
    assert all(ctx.pending is not None for ctx in a._ablation.contexts.values())
    assert all(not m.executions for m in a._ablation.managers.values())
    r.tick('2018-05-29 11:00',{'SPY':100.,'A':100.,'B':100.,'BIL':100.})
    assert r.orders and a.pending is None and a.submitted==1
    assert all(ctx.pending is None for ctx in a._ablation.contexts.values())
    assert all(len(m.executions)==1 for m in a._ablation.managers.values())


def exported_comparison():
    from analyze_export import NAMES,METRICS
    runtime={'Ablation status':'PARTIAL WINDOW — requested end not reached',
        'Research requested end':'2026-10-30','Research last close':'2026-09-02',
        'Ablation observations':'2','Ablation max NAV difference':'0.001',
        'Ablation max cash difference':'0.001'}
    for name in NAMES:
        runtime[name+' metrics']=json.dumps({metric:None if metric=='Sharpe' else .1 for metric in METRICS})
    return {'runtimeStatistics':runtime,'charts':{'Ablation NAV':{'series':{
        'annual_control':{'values':[[100,300000.],[200,300001.]]},
        'SPY matched':{'values':[[100,300000.],[200,300002.]]}}}}}


def test_export_parser_keeps_partial_status_and_all_twelve_metrics():
    from analyze_export import analyze
    rows,nav,meta=analyze(exported_comparison())
    assert len(rows)==12 and all(row['Sharpe'] is None for row in rows)
    assert meta['status'].startswith('PARTIAL WINDOW')
    assert meta['plotted_series_have_full_observation_count']
    assert not meta['native_orders_are_virtual_book_orders']
    assert not meta['unplotted_book_nav_paths_available']
    assert 'SPY matched' in nav


def test_export_parser_refuses_invalid_or_incomplete_metrics():
    from analyze_export import analyze
    data=exported_comparison();data['runtimeStatistics']['Ablation status']='INCOMPLETE'
    with pytest.raises(ValueError,match='validated'):analyze(data)
    data=exported_comparison();del data['runtimeStatistics']['portfolio_geometry metrics']
    with pytest.raises(ValueError,match='Missing ablation metrics'):analyze(data)


def test_runtime_statistics_stay_bounded_through_reviews_and_final_report():
    r=combined_replay();a=r.a
    original=a.set_runtime_statistic
    def bounded(key,value):
        if key not in r.stats and len(r.stats)>=40:raise AssertionError('Runtime statistic budget exhausted: '+key)
        original(key,value)
    a.set_runtime_statistic=bounded
    seed_combined(r)
    for name in MODES:
        for key in ['Research risk scale','Research reviews','Research pending','Research extra rebalances']:
            a._ablation.contexts[name].set_runtime_statistic(key,'test')
    r.tick('2018-05-29 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    a.submitted=2;a.on_end_of_algorithm()
    for key in a.valuation_audit:a.set_runtime_statistic('Valuation '+key,'0')
    a.set_runtime_statistic('Identity bridges applied','1')
    a.set_runtime_statistic('Native ablation probe','PASS')
    a.set_runtime_statistic('Ablation native control','annual_control')
    a.set_runtime_statistic('Research requested end','2026-10-30')
    a.set_runtime_statistic('Ablation hourly repairs','1')
    assert len(r.stats)<=40
    for name in MODES:assert name+' metrics' in r.stats


def test_feed_recheck_is_readable_standalone_no_order_diagnostic():
    source=(ROOT/'dv_feed_recheck.py').read_text();tree=ast.parse(source)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert not any(c.func.attr in {'market_order','set_holdings','liquidate'} for c in calls)
    assert 'DV_FIRST_BAR' in source and 'bar.is_fill_forward' in source
    assert 'bar.symbol.id' in source and 'bar.volume' in source
    assert 'cutoff-timedelta' in source and 'Resolution.DAILY,fill_forward=False' in source
    assert 'set(CONFIG)!=expected' in source


def native_rename_probe_fixture():
    import math
    tree=ast.parse((ROOT/'native_probe.py').read_text())
    cfg=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='PROBE_CONFIG' for t in n.targets)))
    from experiment_config import ABLATION
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_probe_native_rename')
    ns={'PROBE_CONFIG':cfg,'ABLATION':ABLATION,'math':math,'json':json}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'native_probe_actual_rename_check','exec'),ns)
    state={name:{'quantity':10.123456,'basis':97.,'cash':100.,'fees':.2} for name in ['native',*MODES]}
    a=NS(time=pd.Timestamp('2026-02-23 16:00'),_probe_source=Symbol(cfg['source_sid']),
        _probe_prior=None,_probe_rename_events=0,_probe_fresh_rename=False,
        cfg={'execution':{'quantity_step':1e-6}},logs=[])
    a.log=a.logs.append;a._close_for_day=lambda:a.time.normalize()+pd.Timedelta(hours=16)
    a._probe_position_state=lambda:deepcopy(state)
    a.check=lambda data:ns['_probe_native_rename'](a,data)
    a.check(NS(symbol_changed_events={},bars={}))
    a.time=pd.Timestamp('2026-02-24 00:00')
    return a,state


def test_actual_probe_accepts_native_same_sid_rename_and_genuine_continuation_bar():
    a,state=native_rename_probe_fixture()
    a.check(NS(symbol_changed_events={a._probe_source:NS(old_symbol='ATGE',new_symbol='CVSA')},bars={}))
    assert a._probe_rename_events==1
    assert json.loads(a.logs[-1].split(' ',1)[1])['accounts_checked']==13
    a.time=pd.Timestamp('2026-02-24 10:00')
    bar=NS(end_time=a.time,symbol=NS(id=str(a._probe_source),value='CVSA'),is_fill_forward=False,close=97.725,volume=9035.)
    a.check(NS(symbol_changed_events={},bars={a._probe_source:bar}))
    assert a._probe_fresh_rename


@pytest.mark.parametrize('field',['quantity','basis','cash','fees'])
def test_probe_rejects_rename_accounting_changes(field):
    a,state=native_rename_probe_fixture();state['portfolio_geometry'][field]+=.1
    with pytest.raises(RuntimeError,match='Native rename changed portfolio_geometry '+field):
        a.check(NS(symbol_changed_events={a._probe_source:NS(old_symbol='ATGE',new_symbol='CVSA')},bars={}))


@pytest.mark.parametrize('fault',['missing_event','wrong_sid','wrong_ticker','fill_forward','zero_volume'])
def test_probe_rejects_unverified_or_synthetic_continuation(fault):
    a,state=native_rename_probe_fixture();a._probe_rename_events=0 if fault=='missing_event' else 1
    a.time=pd.Timestamp('2026-02-24 10:00')
    bar=NS(end_time=a.time,symbol=NS(id='CVSA 2T' if fault=='wrong_sid' else str(a._probe_source),
        value='ATGE' if fault=='wrong_ticker' else 'CVSA'),is_fill_forward=fault=='fill_forward',
        close=97.725,volume=0. if fault=='zero_volume' else 9035.)
    with pytest.raises(RuntimeError,match='genuine expected CVSA'):
        a.check(NS(symbol_changed_events={},bars={a._probe_source:bar}))


@pytest.mark.parametrize('value',[.11301114507900811,-1.234567891e308,None])
def test_full_metric_export_survives_200_character_display_boundary(value):
    from analyze_export import analyze,METRICS
    mod=production_ablation_module()
    values={key:value for key in METRICS}
    text=mod.metric_export(values)
    assert len(text)<=200 and set(json.loads(text))==set(mod.METRIC_KEYS.values())
    data=exported_comparison()
    for name in MODES:data['runtimeStatistics'][name+' metrics']=text[:200]
    rows,nav,meta=analyze(data)
    for row in rows:
        assert row['risk_off_session_fraction']==(None if value is None else pytest.approx(value,rel=1e-6))


def cached_history_fixture():
    r=combined_replay();a=r.a;cutoff=date(2018,4,30)
    idx=pd.bdate_range(end=pd.Timestamp(cutoff)-pd.Timedelta(days=1),periods=507)
    full=pd.Series(np.arange(len(idx))+100.,index=idx)
    return a,cutoff,idx,full


def test_long_but_gapped_cache_is_backfilled_from_real_asof_daily_bars():
    a,cutoff,idx,full=cached_history_fixture();A,B=Symbol('A'),Symbol('B');calls=[]
    a._ablation.seed_price_history({a.market:full,A:full,B:full.drop(idx[-5])},cutoff)
    assert len(a._ablation.price_cache[B])==506
    def actual_daily(symbols,n,end):
        calls.append((set(symbols),n,end))
        # A vendor return containing an excluded decision-day row must never leak.
        with_today=pd.concat([full,pd.Series([999999.],index=[pd.Timestamp(cutoff)])])
        return {s:with_today.copy() for s in symbols}
    a._ablation.history_source=actual_daily
    prices=a._ablation.history([A,B,a.market],505,cutoff)
    assert calls==[({B,a.market},506,cutoff)]
    canonical=prices[a.market].index[-505:]
    assert not prices[B].reindex(canonical).isna().any()
    assert prices[B].loc[idx[-5]]==full.loc[idx[-5]]
    assert all(d.date()<cutoff for series in prices.values() for d in series.index)
    a._ablation.history([B,A,a.market],505,cutoff)
    assert len(calls)==1 and a._ablation.history_requests==1


def test_genuine_unavailable_daily_history_reports_book_sid_and_dates_without_filling():
    a,cutoff,idx,full=cached_history_fixture();B=Symbol('B');gapped=full.drop(idx[-5])
    a._ablation.seed_price_history({a.market:full,B:gapped},cutoff)
    a._ablation.history_source=lambda symbols,n,end:{s:(gapped if s==B else full) for s in symbols}
    m=a._ablation.managers['portfolio_hmm']
    with pytest.raises(RuntimeError) as exc:m._panel([B,a.market],504,cutoff)
    message=str(exc.value)
    assert 'book=portfolio_hmm' in message and 'cutoff=2018-04-30' in message
    assert '"sid": "B"' in message and str(idx[-5].date()) in message
    assert idx[-5] not in a._ablation.price_cache[B].index
    assert a._ablation.history_requests==1


def test_refreshed_market_calendar_backfills_newly_exposed_asset_gaps():
    a,cutoff,idx,full=cached_history_fixture();A,B=Symbol('A'),Symbol('B');calls=[]
    a._ablation.seed_price_history({a.market:full.drop(idx[-3]),A:full.drop(idx[-3]),B:full.drop(idx[-5])},cutoff)
    def daily(symbols,n,end):
        calls.append(set(symbols));return {s:full.copy() for s in symbols}
    a._ablation.history_source=daily
    prices=a._ablation.history([A,B,a.market],505,cutoff)
    assert calls==[{B,a.market},{A,a.market}]
    assert not pd.DataFrame(prices).reindex(prices[a.market].index[-505:]).isna().any().any()


def test_exact_zero_weight_name_does_not_require_signal_history_or_change_selection_record():
    a,m=manager('portfolio_hmm');zero=Symbol('UNOWNED');original=m.history
    def history(symbols,n,cutoff):
        assert zero not in symbols
        return original(symbols,n,cutoff)
    m.history=history
    m.annual_targets({a.market:1.,zero:0.},date(2018,4,30))
    assert m.base_weights=={a.market:1.}
    assert m.targets[-1]['weights'][str(zero.id)]==0.


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),0.,-1.,'broken'])
def test_corrupted_cached_observation_is_replaced_only_by_observed_daily_history(bad):
    a,cutoff,idx,full=cached_history_fixture();B=Symbol('B');corrupt=full.astype(object)
    corrupt.loc[idx[-4]]=bad;a._ablation.seed_price_history({a.market:full,B:corrupt},cutoff)
    a._ablation.history_source=lambda symbols,n,end:{s:full.copy() for s in symbols}
    prices=a._ablation.history([B,a.market],505,cutoff)
    assert prices[B].loc[idx[-4]]==full.loc[idx[-4]] and a._ablation.history_requests==1


def hourly_source_fixture(bars,close_hour=16):
    symbol=Symbol('WDAY VAP9FER7V5GL');calls=[]
    class History:
        def __getitem__(self,kind):
            def request(*args,**kwargs):calls.append((kind,args,kwargs));return bars
            return request
    hours=NS(get_next_market_close=lambda day,extended:pd.Timestamp(day)+pd.Timedelta(hours=close_hour))
    a=NS(history=History(),securities={symbol:NS(exchange=NS(hours=hours))})
    return a,symbol,calls


def observed_hour(end='2022-06-15 16:00',price=145.,volume=1000.,fill_forward=False,sid='WDAY VAP9FER7V5GL'):
    return NS(end_time=pd.Timestamp(end),close=price,volume=volume,is_fill_forward=fill_forward,symbol=NS(id=sid))


def test_hourly_recovery_uses_actual_exact_close_and_same_daily_asof_scaling():
    from management import session_close_history
    a,s,calls=hourly_source_fixture([observed_hour('2022-06-15 15:00',price=140.),observed_hour()])
    result=session_close_history(a,s,['2022-06-15'],date(2022,6,30),'hour','scaled_raw','TradeBar')
    assert result=={pd.Timestamp('2022-06-15'):145.}
    kind,args,kwargs=calls[0]
    assert kind=='TradeBar' and args[2]==pd.Timestamp('2022-06-30')
    assert kwargs=={'fill_forward':False,'data_normalization_mode':'scaled_raw'}


@pytest.mark.parametrize('bar',[observed_hour('2022-06-15 15:00'),observed_hour(fill_forward=True),
    observed_hour(price=float('nan')),observed_hour(price=0.),observed_hour(volume=0.)])
def test_hourly_recovery_never_substitutes_stale_synthetic_or_invalid_prices(bar):
    from management import session_close_history
    a,s,calls=hourly_source_fixture([bar])
    assert session_close_history(a,s,['2022-06-15'],date(2022,6,30),'hour','scaled_raw','TradeBar')=={}


def test_hourly_recovery_observes_exchange_early_close():
    from management import session_close_history
    a,s,calls=hourly_source_fixture([observed_hour('2022-11-25 13:00')],close_hour=13)
    assert session_close_history(a,s,['2022-11-25'],date(2022,11,30),'hour','scaled_raw','TradeBar')=={pd.Timestamp('2022-11-25'):145.}


@pytest.mark.parametrize('bars,match',[([observed_hour(sid='OTHER')],'identity'),
    ([observed_hour(),observed_hour()],'Duplicate'),
    ([observed_hour('2022-06-30 00:00')],'future/decision')])
def test_hourly_recovery_rejects_ambiguous_wrong_identity_and_future_data(bars,match):
    from management import session_close_history
    a,s,calls=hourly_source_fixture(bars)
    with pytest.raises(RuntimeError,match=match):
        session_close_history(a,s,['2022-06-15'],date(2022,6,30),'hour','scaled_raw','TradeBar')


def test_daily_gap_is_repaired_by_genuine_hourly_close_once_and_audited():
    a,cutoff,idx,full=cached_history_fixture();B=Symbol('B');missing=idx[-5];calls=[]
    a._ablation.seed_price_history({a.market:full,B:full.drop(missing)},cutoff)
    a._ablation.history_source=lambda symbols,n,end:{s:(full.drop(missing) if s==B else full) for s in symbols}
    def actual_hourly(symbol,dates,end):
        calls.append((symbol,dates,end));return {missing:float(full.loc[missing])}
    a._management_session_closes=actual_hourly
    result=a._ablation.history([B,a.market],505,cutoff)
    assert result[B].loc[missing]==full.loc[missing]
    assert len(calls)==1 and len(a._ablation.hourly_repairs)==1
    assert a._ablation.hourly_repairs[0]['source']=='actual_terminal_hourly_bar'
    a._ablation.history([B,a.market],64,cutoff)
    assert len(calls)==1


def test_hourly_repair_budget_and_startup_callback_are_explicit():
    c=config('volatility');del c['signal_history_recovery']
    with pytest.raises(ValueError,match='signal_history_recovery'):validate_experiment(c)
    for budget in [0,6,True]:
        c=config('volatility');c['signal_recovery_max_sessions_per_symbol']=budget
        with pytest.raises(ValueError,match='signal_recovery_max'):validate_experiment(c)
    a=combined_replay().a;a._management_session_closes=None
    cls=production_ablation_module().AblationController
    with pytest.raises(RuntimeError,match='replace main.py'):
        cls(a,a._ablation.cfg,EXPERIMENT,None,Symbol('BIL'),{})


def test_wday_probe_is_standalone_no_order_and_checks_exact_failed_sid_and_session():
    source=(ROOT/'wday_signal_probe.py').read_text();tree=ast.parse(source)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert not any(c.func.attr in {'market_order','set_holdings','liquidate'} for c in calls)
    assert 'WDAY VAP9FER7V5GL' in source and '2022-06-15' in source
    assert 'session_close_history(' in source and 'PROBE)!=expected' in source


def missing_review_fixture(mode='volatility'):
    a,m=manager(mode);A=Symbol('A')
    m.annual_targets({a.market:.5,A:.5},date(2022,5,31))
    m.scale=.6;m.risk_off=True
    good=m.history
    def absent(symbols,n,cutoff):
        prices=good(symbols,n,cutoff);prices[A]=prices[A].drop(prices[A].index[-5]);return prices
    m.history=absent
    return a,m,good


def test_missing_monthly_signal_retains_prior_scale_and_does_not_trade_or_duplicate_review():
    a,m,good=missing_review_fixture();prior=m.weights();valid=m.reviewed_date
    m.after_close(date(2022,6,30),date(2022,7,1))
    assert m.scale==.6 and m.risk_off and m.weights()==prior and a.pending is None
    assert m.reviewed_date==valid and len(m.missed_reviews)==1
    assert m.missed_reviews[0]['last_valid_review']=='2022-05-31'
    m.after_close(date(2022,6,30),date(2022,7,1))
    assert len(m.missed_reviews)==1
    m.history=good;m.after_close(date(2022,7,29),date(2022,8,1))
    assert m.reviewed_date==date(2022,7,29) and len(m.missed_reviews)==1


def test_missing_quarterly_signal_still_resets_targets_at_prior_scale():
    a,m,good=missing_review_fixture('quarterly_volatility')
    m.after_close(date(2022,7,29),date(2022,8,1))
    assert a.pending_kind=='quarterly' and a.formation_date==date(2022,7,29)
    assert a.pending=={a.market:.3,Symbol('A'):.3,Symbol('BIL'):.4}
    assert m.scale==.6 and len(m.missed_reviews)==1


def test_later_annual_allocation_can_use_prior_global_scale_with_missed_signal_flag():
    a,m,good=missing_review_fixture()
    target=m.annual_targets({a.market:.3,Symbol('A'):.7},date(2022,10,31))
    assert target[a.market]==pytest.approx(.18) and target[Symbol('A')]==pytest.approx(.42)
    assert target[Symbol('BIL')]==.4 and m.scale==.6
    assert m.missed_reviews[0]['kind']=='annual'


def test_first_signal_and_explicit_stop_policy_remain_strict():
    from management import SignalDataUnavailable
    a,m=manager('volatility')
    def no_history(*args):raise SignalDataUnavailable('provider gap')
    m.history=no_history
    for _ in range(2):
        with pytest.raises(SignalDataUnavailable):m.annual_targets({a.market:1.},date(2022,6,30))
    assert m.reviewed_date is None and not m.missed_reviews
    a,m,good=missing_review_fixture();m.cfg['missing_signal_policy']='stop'
    with pytest.raises(SignalDataUnavailable):m.after_close(date(2022,6,30),date(2022,7,1))
    assert not m.missed_reviews
    c=config('volatility');del c['missing_signal_policy']
    with pytest.raises(ValueError,match='missing_signal_policy'):validate_experiment(c)
    c=config('volatility');c['missing_signal_policy']='silently_guess'
    with pytest.raises(ValueError,match='missing_signal_policy'):validate_experiment(c)


@pytest.mark.parametrize('failure',[RuntimeError('HMM convergence failure'),ValueError('invalid config')])
def test_missing_signal_policy_does_not_swallow_model_or_programming_errors(failure):
    a,m,good=missing_review_fixture()
    def broken(*args):raise failure
    m._review=broken
    with pytest.raises(type(failure),match=str(failure)):
        m.after_close(date(2022,6,30),date(2022,7,1))
    assert not m.missed_reviews


def test_repeated_unavailable_window_is_not_downloaded_for_each_paired_book():
    from management import SignalDataUnavailable
    a,cutoff,idx,full=cached_history_fixture();B=Symbol('B');calls=[]
    a._ablation.seed_price_history({a.market:full,B:full.drop(idx[-5])},cutoff)
    def daily(symbols,n,end):
        calls.append(symbols);return {s:full.drop(idx[-5]) if s==B else full for s in symbols}
    a._ablation.history_source=daily
    for _ in range(2):
        with pytest.raises(SignalDataUnavailable):a._ablation.history([B,a.market],505,cutoff)
    assert len(calls)==1


def test_missing_review_counts_survive_export_without_becoming_legacy_zero_defaults():
    from analyze_export import analyze,BOOK_CODES
    data=exported_comparison();data['runtimeStatistics']['Ablation missed reviews']=json.dumps(
        {code:2 if name=='volatility' else 0 for name,code in BOOK_CODES.items()})
    rows,nav,meta=analyze(data)
    assert next(row for row in rows if row['name']=='volatility')['missed_reviews']==2
    assert meta['missing_reviews_flagged'] and meta['missing_review_counts_available']
    old_rows,_,old_meta=analyze(exported_comparison())
    assert all(row['missed_reviews'] is None for row in old_rows)
    assert not old_meta['missing_review_counts_available']


def test_real_close_callbacks_continue_with_provider_gap_and_export_flagged_counts():
    r=combined_replay();seed_combined(r);a=r.a
    for day in ['2018-05-29','2018-05-30']:
        r.tick(day+' 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    idx=pd.bdate_range(end='2018-05-30',periods=507)
    full=pd.Series(np.arange(507)+100.,index=idx);gap=idx[-5]
    a._ablation.seed_price_history({a.market:full,Symbol('B'):full.drop(gap)},date(2018,5,31))
    a._ablation.history_source=lambda symbols,n,end:{s:full.drop(gap) if s==Symbol('B') else full for s in symbols}
    native_orders=len(r.orders)
    r.tick('2018-05-31 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    assert a.replay_failure is None
    counts=json.loads(r.stats['Ablation missed reviews'])
    assert counts['V']==counts['QV']==counts['PH']==counts['QPH']==counts['PG']==counts['QPG']==1
    assert counts['A']==counts['Q']==counts['H']==counts['G']==0
    a._ablation.finish(True,'PARTIAL WINDOW — requested end not reached')
    assert 'MISSING SIGNAL REVIEWS' in r.stats['Ablation status']
    r.tick('2018-06-01 10:00',{'SPY':100.,'B':100.,'BIL':100.})
    assert len(r.orders)==native_orders


@pytest.mark.parametrize('callback,valid',[
    ('2018-05-29 16:00',True),('2018-05-29 23:59',True),
    ('2018-05-30 00:00',True),('2018-05-30 09:29',True),
    ('2018-05-30 09:30',False),('2018-05-30 16:00',False),
])
def test_end_callback_accepts_only_recorded_close_or_overnight_before_next_open(callback,valid):
    r=combined_replay();seed_combined(r);a=r.a
    r.tick('2018-05-29 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    a.submitted=2;a.time=pd.Timestamp(callback)
    a.on_end_of_algorithm()
    assert r.stats['Replay status'].startswith('PARTIAL WINDOW' if valid else 'INCOMPLETE')
    if valid:
        assert r.stats['Research last close']=='2018-05-29'
        assert r.stats['Ablation status'].startswith('PARTIAL WINDOW')
        assert 'annual_control metrics' in r.stats
    else:
        assert 'session_boundary' in r.stats['Failed final checks']
        assert 'annual_control metrics' not in r.stats


def test_end_boundary_uses_holiday_calendar_instead_of_calendar_day_tolerance():
    r=combined_replay();a=r.a
    last=date(2018,5,25)  # next session after this Friday is Tuesday, not Monday
    for callback in ['2018-05-26 12:00','2018-05-28 12:00','2018-05-29 09:29']:
        a.time=pd.Timestamp(callback);assert a._end_close_matches(last)
    a.time=pd.Timestamp('2018-05-29 09:30');assert not a._end_close_matches(last)
    a.time=pd.Timestamp('2018-05-25 12:00');assert not a._end_close_matches(last)
    assert not a._end_close_matches(None)


@pytest.mark.parametrize('fault',['native_stale','shadow_stale','shadow_length','pending_native'])
def test_final_data_or_accounting_failures_remain_invalid_and_report_specific_reason(fault):
    r=combined_replay();seed_combined(r);a=r.a
    r.tick('2018-05-29 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    a.submitted=2;a.time=pd.Timestamp('2018-05-30 00:00')
    if fault=='native_stale':a._research_last_stale_age=96.
    elif fault=='shadow_stale':a._ablation.books['quarterly_portfolio_geometry'].last_stale_age=96.
    elif fault=='shadow_length':a._ablation.books['quarterly_portfolio_geometry'].values.pop()
    elif fault=='pending_native':a.pending={a.market:1.}
    a.on_end_of_algorithm()
    assert r.stats['Replay status'].startswith('INCOMPLETE')
    assert r.stats['Ablation status'].startswith('INCOMPLETE')
    if fault=='native_stale':assert 'fresh_marks' in r.stats['Failed final checks']
    elif fault=='shadow_stale':assert 'QPG:stale=96h' in r.stats['Ablation failed checks']
    elif fault=='shadow_length':assert 'QPG:length' in r.stats['Ablation failed checks']
    elif fault=='pending_native':assert 'no_pending' in r.stats['Failed final checks']
    assert len(a.captured_allocations)==1


def test_unexecuted_final_research_review_is_disclosed_at_midnight_callback():
    r=combined_replay();seed_combined(r);a=r.a
    r.tick('2018-05-29 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    ctx=a._ablation.contexts['quarterly'];ctx.pending={a.market:1.};ctx.formation_date=date(2018,5,29)
    a.submitted=2;a.time=pd.Timestamp('2018-05-30 00:00')
    a.on_end_of_algorithm()
    assert r.stats['Replay status'].startswith('PARTIAL WINDOW')
    assert r.stats['Ablation unexecuted final decisions']=='quarterly'


def test_overnight_callback_does_not_count_an_unreached_new_decision_date():
    r=combined_replay();seed_combined(r);a=r.a
    r.tick('2018-05-29 16:00',{'SPY':100.,'B':100.,'BIL':100.})
    a.decisions.append(date(2018,5,30))
    a.submitted=2;a.time=pd.Timestamp('2018-05-30 00:00')
    a.on_end_of_algorithm()
    assert r.stats['Replay status'].startswith('PARTIAL WINDOW')
    assert r.stats['Research annual executions']=='2'
