"""Funding accounting and actual cloud-method wiring on small artificial paths."""
import ast,importlib.util,json,sys
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

CLOUD=Path(__file__).parent/'hrc_strategy_funded'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

CFG=load('_funded_config',CLOUD/'strategy_config.py').CONFIG
FUNDING=load('_funded_ledger',CLOUD/'funding.py')
sys.modules['funding']=FUNDING
VALIDATE=load('_funded_validation',CLOUD/'config_validation.py').validate_config
PERF=load('_funded_performance',CLOUD/'performance.py')
EXEC=load('_funded_execution',CLOUD/'execution.py')

class Cash:
    def __init__(self,amount):self.amount=amount
    def add_amount(self,amount):self.amount+=amount


def test_funding_config_is_explicit_and_rejects_missing_unknown_and_bad_schedule():
    VALIDATE(deepcopy(CFG))
    assert CFG['funding']['schedule']==[{'date':'2018-10-31','amount_usd':150000.}]
    changes=[lambda c:c.pop('funding'),lambda c:c['funding'].update(typo=True),
        lambda c:c['funding']['schedule'][0].update(amount_usd=-1),
        lambda c:c['funding']['schedule'][0].update(extra=1),
        lambda c:c['funding']['schedule'][0].update(date='2018-11-01'),
        lambda c:c['funding'].update(schedule=c['funding']['schedule']*2)]
    for change in changes:
        cfg=deepcopy(CFG);change(cfg)
        with pytest.raises(ValueError):VALIDATE(cfg)


def test_deposit_is_once_at_close_and_late_missing_date_is_loud():
    ledger=FUNDING.FundingLedger(CFG);cash=Cash(300000)
    assert ledger.deposit_at_close(pd.Timestamp('2018-10-30').date(),cash)==0
    when=pd.Timestamp('2018-10-31').date()
    assert ledger.deposit_at_close(when,cash)==150000
    assert ledger.deposit_at_close(when,cash)==0
    assert cash.amount==450000 and ledger.total_deposits==150000
    ledger=FUNDING.FundingLedger(CFG)
    with pytest.raises(RuntimeError,match='Missed scheduled'):ledger.deposit_at_close(pd.Timestamp('2018-11-01').date(),Cash(0))


def test_deposit_is_not_investment_return_or_drawdown_recovery():
    cfg=deepcopy(CFG);cfg['start_date']='2018-10-29'
    observations=[('2018-10-30',330000),('2018-10-31',447000),('2018-11-01',447000)]
    result=PERF.summarize(observations,[0,0,0],cfg,[0,150000,0])
    # +10%, -10%, then flat: deposit cannot hide the 10% loss.
    assert result['total_return']==pytest.approx(-.01)
    assert result['max_drawdown']==pytest.approx(-.1)
    assert result['contributed_capital']==450000
    assert result['investment_gain']==-3000
    flat=PERF.summarize([('2018-10-30',300000),('2018-10-31',450000)],[0,0],cfg,[0,150000])
    assert flat['total_return']==0 and flat['max_drawdown']==0 and flat['Sharpe'] is None


def test_no_flow_metrics_match_baseline_performance():
    base=load('_base_no_flow_performance',CLOUD.parent/'hrc_strategy/performance.py')
    observations=[('2016-10-31',300000),('2016-11-01',303000),('2016-11-02',300500)]
    expected=base.summarize(observations,[.02]*3,CFG)
    result=PERF.summarize(observations,[.02]*3,CFG,[0,0,0])
    for key in expected:
        if isinstance(expected[key],float):assert result[key]==pytest.approx(expected[key])
        else:assert result[key]==expected[key]


def test_benchmark_new_deposit_does_not_earn_overnight_gap_or_ex_date_dividend():
    ledger=FUNDING.FundingLedger(CFG)
    ledger.invest_benchmark_cash(100.)
    ledger.mark_benchmark(300000,100,100,0)
    ledger.deposit_at_close(pd.Timestamp('2018-10-31').date(),Cash(0))
    ledger.invest_benchmark_cash(110.)
    # Old $300k earns 20% plus 1% dividend; new $150k earns 120/110-1.
    result=ledger.mark_benchmark(450000,100,120,1)
    assert result==pytest.approx(300000*1.21+150000*120/110)
    assert ledger.intraday_benchmark_purchase is None and ledger.benchmark_idle_cash==0
    assert ledger.complete


def algorithm_class():
    tree=ast.parse((CLOUD/'main.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    namespace={'QCAlgorithm':object,'json':json,'fresh_common_prices':EXEC.fresh_common_prices,
        'valuation_prices':EXEC.valuation_prices,'mark_passive_benchmark':EXEC.mark_passive_benchmark,'target_quantities':EXEC.target_quantities,'trade_deltas':EXEC.trade_deltas,
        'OrderStatus':SimpleNamespace(FILLED='filled')}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'funded_cloud_methods','exec'),namespace)
    return namespace['GlanceHistoricalStrategy']


def test_actual_close_method_deposits_once_and_next_execution_sizes_using_new_capital():
    cls=algorithm_class();obj=cls();cash=Cash(300000);positions={}
    class Portfolio:
        def __init__(self):self.cash_book={'USD':cash}
        @property
        def cash(self):return cash.amount
        @property
        def total_portfolio_value(self):return cash.amount+sum(positions.values())*100
        def values(self):return [SimpleNamespace(symbol=s,quantity=q,invested=q!=0) for s,q in positions.items()]
    obj.securities={}
    obj._observed_marks={}
    obj.valuation_audit={'stale_sessions':0,'stale_marks':0,'max_mark_age_hours':0.}
    obj.portfolio=Portfolio();obj._funding=FUNDING.FundingLedger(CFG);obj.cfg=deepcopy(CFG)
    obj._funding.invest_benchmark_cash(100.);obj._funding.mark_benchmark(300000,100,100,0)
    obj._next_session_date=lambda after:(pd.Timestamp(after)+pd.Timedelta(days=1)).date()
    obj.time=pd.Timestamp('2018-10-31 16:00');obj.last_eod=None;obj.previous_benchmark=100.
    obj.market='SPY';obj.clock='QQQ';obj.benchmark_wealth=300000.;obj.benchmark_dividends=0.
    obj.strategy_values=[];obj.benchmark_values=[];obj.rf_values=[];obj.external_flows=[]
    obj.pending={'SPY':1.};obj.formation_date=obj.time.date();obj.submitted=0
    obj.risk_free_interest_rate_model=SimpleNamespace(get_interest_rate=lambda when:0.)
    obj.log=lambda message:None;obj.debug=obj.log
    bars={'SPY':SimpleNamespace(end_time=obj.time,close=100.)}
    data=SimpleNamespace(bars=bars)
    obj._record_session_close(data);obj._record_session_close(data)
    assert cash.amount==450000 and obj.external_flows==[150000]
    assert obj.strategy_values[0][1]==obj.benchmark_values[0][1]==450000
    obj.time=pd.Timestamp('2018-11-01 10:00');bars['SPY'].end_time=obj.time
    obj._close_for_day=lambda:pd.Timestamp('2018-11-01 16:00')
    obj.securities={'SPY':SimpleNamespace(is_tradable=True,has_data=True,price=100.)}
    obj.transactions=SimpleNamespace(get_open_orders=lambda:[])
    def order(symbol,quantity,**kwargs):
        positions[symbol]=quantity;cash.add_amount(-quantity*100)
        return SimpleNamespace(status='filled')
    obj.market_order=order
    obj._execute_pending(data)
    assert positions['SPY']==4410 and cash.amount==9000
    assert obj.submitted==1 and obj.pending is None
    obj.time=pd.Timestamp('2018-11-01 16:00');bars['SPY'].end_time=obj.time
    obj._record_session_close(data)
    assert obj.external_flows==[150000,0] and obj.benchmark_wealth==450000
    result=PERF.summarize(obj.strategy_values,obj.rf_values,CFG,obj.external_flows)
    assert result['total_return']==0 and result['contributed_capital']==450000


def test_strategy_math_and_selection_unchanged_and_free_project_size():
    base=CLOUD.parent/'hrc_strategy'
    modified={'main.py','strategy_config.py','config_validation.py','performance.py'}
    for path in base.glob('*.py'):
        if path.name not in modified:assert path.read_bytes()==(CLOUD/path.name).read_bytes()
    files=list(CLOUD.glob('*.py'));assert len(files)==24
    for path in files:
        assert path.stat().st_size<32000
        compile(path.read_text(),str(path),'exec')
