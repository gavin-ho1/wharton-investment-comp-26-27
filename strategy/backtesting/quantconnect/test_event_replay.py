"""Small fake market around actual QC callbacks; not the native .net LEAN engine."""
import ast,importlib.util,json,math
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Cash:
    def __init__(self,value):self.amount=value
    def add_amount(self,value):self.amount+=value

class Holding:
    def __init__(self,symbol,quantity):self.symbol=symbol;self.quantity=quantity
    @property
    def invested(self):return self.quantity!=0

class Portfolio:
    def __init__(self,securities):
        self.securities=securities;self.positions={s:Holding(s,1000.) for s in ['SPY','A']}
        self.cash_book={'USD':Cash(100000.)}
    def values(self):return list(self.positions.values())
    def __getitem__(self,symbol):
        if symbol not in self.positions:self.positions[symbol]=Holding(symbol,0.)
        return self.positions[symbol]
    @property
    def cash(self):return self.cash_book['USD'].amount
    @property
    def total_portfolio_value(self):return self.cash+sum(h.quantity*self.securities[h.symbol].price for h in self.positions.values())

class Replay:
    def __init__(self,variant):
        folder=ROOT/variant;self.folder=folder
        self.e=module('_replay_exec_'+variant,folder/'execution.py')
        cfg=module('_replay_cfg_'+variant,folder/'strategy_config.py').CONFIG
        tree=ast.parse((folder/'main.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
        status=NS(INVALID='invalid',CANCELED='canceled',FILLED='filled')
        ns={'QCAlgorithm':object,'pd':pd,'json':json,'math':math,'SplitType':NS(SPLIT_OCCURRED='split'),
            'OrderStatus':status,**{name:getattr(self.e,name) for name in ['fresh_common_prices','valuation_prices',
                'observe_market_data','mark_passive_benchmark','target_quantities','trade_deltas']}}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),'actual_cloud_callbacks','exec'),ns)
        a=ns['GlanceHistoricalStrategy']();self.a=a;a.cfg=cfg;a.market='SPY';a.clock='QQQ'
        def next_open(midnight,extended):
            if pd.Timestamp(midnight).date()<=pd.Timestamp('2018-05-29').date():return pd.Timestamp('2018-05-29 09:30')
            return (pd.Timestamp(midnight)+pd.offsets.BDay(0)).replace(hour=9,minute=30)
        a.securities={s:NS(price=100.,is_tradable=True,has_data=True) for s in ['SPY','A','B','QQQ']}
        a.securities['QQQ'].exchange=NS(hours=NS(get_next_market_open=next_open))
        a.portfolio=Portfolio(a.securities);a._close_for_day=lambda:a.time.normalize()+pd.Timedelta(hours=16)
        a._selection=NS(_advance_formation=lambda:None)
        a._identity_bridges=NS(advance=lambda data:None,unresolved_held=lambda:False,transfers=[],check_filled_order=lambda event:None)
        a._observed_marks={s:self.mark(pd.Timestamp('2018-05-25 16:00'),100.) for s in ['A','SPY']}
        a._delisting_symbols=set();a._expected_close_date=pd.Timestamp('2018-05-29').date()
        a.previous_benchmark=100.;a.benchmark_wealth=300000.;a.benchmark_dividends=0.
        a.benchmark_idle_cash=0.;a.benchmark_purchase=None
        a.last_eod=pd.Timestamp('2018-05-25').date();a.pending=None;a.formation_date=a.last_eod
        a.submitted=0;a.completed_orders=0;a.replay_failure=None;a.replay_phase='holding_portfolio'
        a.valuation_audit={'stale_sessions':0,'stale_marks':0,'max_mark_age_hours':0.}
        a.strategy_values=[(a.last_eod,300000.)];a.benchmark_values=[(a.last_eod,300000.)];a.rf_values=[0.]
        a.risk_free_interest_rate_model=NS(get_interest_rate=lambda when:0.)
        self.logs=[];self.stats={};a.log=self.logs.append;a.debug=a.log
        a.set_runtime_statistic=lambda k,v:self.stats.update({k:v})
        a.transactions=NS(get_open_orders=lambda:[]);self.orders=[];self.reject=False
        def order(symbol,quantity,**kwargs):
            self.orders.append((symbol,quantity))
            if self.reject:return NS(status='invalid')
            price=a.securities[symbol].price*(1+math.copysign(cfg['execution']['slippage_bps']/10000,quantity))
            fee=self.e.fee_amount(quantity,a.securities[symbol].price,price,cfg['execution']['fee_bps'])
            a.portfolio.cash_book['USD'].add_amount(-quantity*price-fee)
            a.portfolio[symbol].quantity+=quantity
            a.on_order_event(NS(status='filled',symbol=symbol,fill_price=price,fill_quantity=quantity))
            return NS(status='filled')
        a.market_order=order
        if variant.endswith('_funded'):
            f=module('_replay_funding',folder/'funding.py');a._funding=f.FundingLedger(cfg)
            a._funding.invest_benchmark_cash(100.);a._funding.mark_benchmark(300000,100,100,0)
            a.external_flows=[0.]

    @staticmethod
    def mark(time,price):return {'time':time,'close':price,'split_close':price,'adjusted_close':price,'actions':[]}

    def tick(self,time,prices,dividends=None,splits=None,clock=True):
        a=self.a;a.time=pd.Timestamp(time)
        dividends={} if dividends is None else dividends;splits={} if splits is None else splits
        for symbol,factor in splits.items():
            a.portfolio[symbol].quantity/=factor;a.securities[symbol].price*=factor
        for symbol,amount in dividends.items():a.portfolio.cash_book['USD'].add_amount(a.portfolio[symbol].quantity*amount)
        bars={s:NS(end_time=a.time,close=price) for s,price in prices.items()}
        for s,price in prices.items():a.securities[s].price=price
        if clock:bars['QQQ']=NS(end_time=a.time,close=100.)
        data=NS(bars=bars,dividends={s:NS(time=a.time.normalize(),distribution=x) for s,x in dividends.items()},
                splits={s:NS(time=a.time.normalize(),type='split',split_factor=x) for s,x in splits.items()},delistings={})
        a.on_data(data)

@pytest.fixture(params=['hrc_strategy','hrc_strategy_funded'])
def replay(request):return Replay(request.param)


def test_holiday_gap_then_fresh_close_has_no_fabricated_return(replay):
    replay.tick('2018-05-29 16:00',{'SPY':100.})
    replay.tick('2018-05-30 16:00',{'SPY':100.,'A':100.})
    assert [v for d,v in replay.a.strategy_values]==[300000.]*3
    assert replay.a.valuation_audit['stale_sessions']==1 and not replay.orders


def test_stale_ex_dividend_mark_does_not_double_count_cash(replay):
    replay.tick('2018-05-29 09:31',{},dividends={'A':1.})
    replay.tick('2018-05-29 16:00',{'SPY':100.})
    assert replay.a.portfolio.total_portfolio_value==301000.
    assert replay.a.strategy_values[-1][1]==300000.
    replay.tick('2018-05-30 16:00',{'SPY':100.,'A':99.})
    assert replay.a.strategy_values[-1][1]==300000.
    assert any('corporate_action_adjusted_observed_close' in line for line in replay.logs)


@pytest.mark.parametrize('factor',[.1,.5,2.,5.])
def test_split_during_missing_bar_preserves_dollar_wealth(replay,factor):
    replay.tick('2018-05-29 09:31',{},splits={'A':factor})
    replay.tick('2018-05-29 16:00',{'SPY':100.})
    assert replay.a.strategy_values[-1][1]==pytest.approx(300000.)


def test_missing_clock_close_cannot_silently_drop_a_session(replay):
    replay.tick('2018-05-29 16:00',{'SPY':100.,'A':100.},clock=False)
    with pytest.raises(RuntimeError,match='Missing recorded trading-session close'):
        replay.tick('2018-05-30 09:31',{})
    assert replay.a.replay_failure=='RuntimeError'


@pytest.mark.parametrize('fault',['missing_benchmark','nan_price','infinite_price','negative_price','expired_mark','unknown_mark','unexplained_mark'])
def test_corrupted_or_unverifiable_values_stop_with_diagnostics(replay,fault):
    a=replay.a;prices={'SPY':100.}
    if fault=='missing_benchmark':prices={}
    if fault in ['nan_price','infinite_price','negative_price']:
        prices['A']={'nan_price':float('nan'),'infinite_price':float('inf'),'negative_price':-1.}[fault]
    if fault=='expired_mark':a._observed_marks['A']['time']=pd.Timestamp('2018-05-20')
    if fault=='unknown_mark':del a._observed_marks['A']
    if fault=='unexplained_mark':a.securities['A'].price=101.
    with pytest.raises((RuntimeError,ValueError)):
        replay.tick('2018-05-29 16:00',prices)
    assert a.replay_failure is not None and len(a.strategy_values)==1


def test_orders_wait_for_fresh_common_bars_then_sell_before_buy(replay):
    a=replay.a;a.pending={'SPY':.5,'B':.5}
    replay.tick('2018-05-29 10:00',{'SPY':100.,'B':100.})
    assert not replay.orders
    replay.tick('2018-05-29 11:00',{'SPY':100.,'A':100.,'B':100.})
    assert replay.orders[0]==('A',-1000.)
    assert all(q>0 for s,q in replay.orders[1:])
    assert 0<a.portfolio.cash<300000*.02
    assert a.pending is None and a.submitted==1


def test_rejected_sell_cannot_be_followed_by_purchases(replay):
    replay.a.pending={'SPY':.5,'B':.5};replay.reject=True
    with pytest.raises(RuntimeError,match='did not fully fill'):
        replay.tick('2018-05-29 10:00',{'SPY':100.,'A':100.,'B':100.})
    assert replay.orders==[('A',-1000.)]
    assert replay.a.pending is not None


def test_random_fractional_sizing_is_bounded_self_financing_and_on_grid():
    e=module('_fraction_sizing',ROOT/'hrc_strategy/execution.py');rng=np.random.default_rng(109)
    for _ in range(500):
        nav=float(rng.uniform(1000,1e7));names=list('ABCDE');weights=dict(zip(names,rng.dirichlet(np.ones(5))))
        prices=dict(zip(names,rng.uniform(1,100000,5)));targets=e.target_quantities(nav,weights,prices,.02,.000001)
        cost=sum(q*prices[s] for s,q in targets.items())
        assert cost<=nav*.98+1e-6
        for s,q in targets.items():
            assert q>=0 and q*prices[s]<=nav*.98*weights[s]+1e-6
            assert abs(q*1e6-round(q*1e6))<1e-5
        # Fractional sizing prevents a high price alone forcing all allocations to zero.
        assert any(q>0 for q in targets.values())


def test_missing_final_close_cannot_be_reported_as_completed(replay):
    a=replay.a;a.replay_initialized=True;a._formation_work=None;a.preflight_complete=False
    if replay.folder.name.endswith('_funded'):a._funding.cursor=len(a._funding.schedule)
    a.decisions=a.cfg['decision_dates'];a.submitted=len(a.decisions);a.completed_orders=1
    a.time=pd.Timestamp('2026-10-30 16:00')
    a.strategy_values=[(pd.Timestamp('2026-10-28').date(),300000.),(pd.Timestamp('2026-10-29').date(),301000.)]
    a.on_end_of_algorithm()
    assert 'INCOMPLETE' in replay.stats['Replay status']


def test_pending_orders_cannot_slip_into_a_later_execution_session(replay):
    a=replay.a;a.pending={'SPY':1.};a._expected_close_date=pd.Timestamp('2018-05-30').date()
    with pytest.raises(RuntimeError,match='Missed intended annual execution session'):
        replay.tick('2018-05-30 10:00',{'SPY':100.,'A':100.})
    assert not replay.orders


def test_deposit_must_immediately_increase_native_portfolio_value():
    r=Replay('hrc_strategy_funded');a=r.a
    a._expected_close_date=pd.Timestamp('2018-10-31').date()
    a.portfolio.__class__=type('CachedPortfolio',(Portfolio,),{'total_portfolio_value':property(lambda self:300000.)})
    with pytest.raises(RuntimeError,match='Deposit not reflected immediately'):
        r.tick('2018-10-31 16:00',{'SPY':100.,'A':100.})
    assert len(a.strategy_values)==1


def test_initial_benchmark_cash_has_no_head_start_before_first_execution():
    e=module('_initial_benchmark',ROOT/'hrc_strategy/execution.py')
    assert e.mark_passive_benchmark(300000,100,110,1,300000,None)==300000
    assert e.mark_passive_benchmark(300000,110,120,1,0,(300000,112))==pytest.approx(300000*120/112)


def test_duplicate_closing_slice_does_not_duplicate_nav_or_stale_counts(replay):
    replay.tick('2018-05-29 16:00',{'SPY':100.})
    replay.tick('2018-05-29 16:00',{'SPY':100.})
    assert len(replay.a.strategy_values)==2
    assert replay.a.valuation_audit['stale_sessions']==1


def test_actual_exchange_close_method_records_half_day_session(replay):
    a=replay.a;del a._close_for_day
    a._session_date=None;a._session_close=None
    a.securities['QQQ'].exchange.hours.get_next_market_close=lambda midnight,extended:pd.Timestamp('2018-11-23 13:00')
    a._expected_close_date=pd.Timestamp('2018-11-23').date()
    if replay.folder.name.endswith('_funded'):a._funding.cursor=len(a._funding.schedule)
    replay.tick('2018-11-23 13:00',{'SPY':100.,'A':100.})
    assert a.last_eod==pd.Timestamp('2018-11-23').date()
    assert a._expected_close_date==pd.Timestamp('2018-11-26').date()
    assert a.replay_failure is None


def test_benchmark_split_does_not_create_a_false_loss(replay):
    replay.tick('2018-05-29 09:31',{},splits={'SPY':.5})
    replay.tick('2018-05-29 16:00',{'SPY':50.,'A':100.})
    assert replay.a.strategy_values[-1][1]==pytest.approx(300000.)
    assert replay.a.benchmark_values[-1][1]==pytest.approx(300000.)


def test_late_dividend_event_does_not_adjust_an_already_ex_date_trade_again(replay):
    replay.tick('2018-05-29 10:00',{'A':99.,'SPY':100.})
    replay.tick('2018-05-29 11:00',{},dividends={'A':1.})
    replay.tick('2018-05-29 16:00',{'SPY':100.})
    assert replay.a.strategy_values[-1][1]==pytest.approx(300000.)


def test_actual_callbacks_cross_stopped_feed_and_value_continuation(replay):
    """Clock-only slices must activate migration; EOD must value new SID, not old mark."""
    a=replay.a;rule=a.cfg['identity_bridges'][0];old=rule['from_sid'];new=rule['to_sid']
    if replay.folder.name.endswith('_funded'):a._funding.cursor=len(a._funding.schedule)
    class Sid(str):
        @property
        def id(self):return str(self)
    class Position(Holding):
        average_price=80.
        def set_holdings(self,basis,quantity):self.average_price=basis;self.quantity=quantity
    q=10. if replay.folder.name.endswith('_funded') else 10.123456
    a.portfolio.positions={'SPY':Position('SPY',1000.),old:Position(old,q)}
    a.portfolio.total_fees=0.;a.portfolio.invalidate_total_portfolio_value=lambda:None
    a.securities[old]=NS(price=98.54,is_tradable=True,has_data=True)
    a.last_eod=pd.Timestamp('2026-02-23').date();a._expected_close_date=pd.Timestamp('2026-02-24').date()
    a._observed_marks={old:replay.mark(pd.Timestamp('2026-02-23 16:00'),98.54)}
    a._session_date=None;a._session_close=None
    def subscribe(symbol):
        a.securities[symbol]=NS(price=0.,is_tradable=True,has_data=False)
        a.portfolio.positions[symbol]=Position(symbol,0.)
        return symbol
    a._identity_bridges=replay.e.IdentityBridgeController(a,a.cfg['identity_bridges'],lambda sid,label:Sid(sid),subscribe)
    nav_before=a.portfolio.total_portfolio_value;cash=a.portfolio.cash
    replay.tick('2026-02-24 09:31',{})
    assert a._identity_bridges.rules[0]['prepared'] and not a._identity_bridges.transfers
    replay.tick('2026-02-24 10:00',{new:97.725})
    assert len(a._identity_bridges.transfers)==1 and a.portfolio[old].quantity==0
    assert a.portfolio[new].quantity==q and a.portfolio[new].average_price==80.
    replay.tick('2026-02-24 16:00',{'SPY':100.,new:99.57})
    assert a.strategy_values[-1][1]==pytest.approx(nav_before+q*(99.57-98.54))
    assert a.portfolio.cash==cash and not replay.orders and a.valuation_audit['stale_sessions']==0
    assert old in a._observed_marks and a._observed_marks[old]['time']==pd.Timestamp('2026-02-23 16:00')
    assert a._observed_marks[new]['time']==pd.Timestamp('2026-02-24 16:00')


def test_native_rename_liquidation_sets_failure_before_cleanup(replay):
    a=replay.a;a.time=pd.Timestamp('2026-02-24 09:31')
    a._identity_bridges=replay.e.IdentityBridgeController(a,a.cfg['identity_bridges'],lambda sid,label:sid,lambda symbol:symbol)
    old=a.cfg['identity_bridges'][0]['from_sid']
    with pytest.raises(RuntimeError,match='sold before verified transfer'):
        a.on_order_event(NS(status='filled',symbol=old,fill_quantity=-10.))
    assert a.replay_failure=='RuntimeError' and a.replay_phase=='identity_bridge_order'
