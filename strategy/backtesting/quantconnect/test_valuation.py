"""Audited marking may use old observations; actual execution remains fresh-only."""
from datetime import datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import importlib.util,ast,json
import pytest
import pandas as pd

ROOT=Path(__file__).parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

@pytest.fixture(params=['hrc_strategy','hrc_strategy_funded'])
def code(request):
    folder=ROOT/request.param
    return folder,load('_valuation_'+request.param,folder/'execution.py')


def bar(time,price):return SimpleNamespace(end_time=time,close=price)

def mark(time,price=50.):
    return {'time':time,'close':price,'split_close':price,'adjusted_close':price,'actions':[]}


def test_missing_last_hour_uses_observed_mark_and_reports_age(code):
    folder,e=code;now=datetime(2018,5,29,16)
    prices,stale=e.valuation_prices({'SPY':bar(now,270)}, {'SPY','A'},
        {'A':mark(now-timedelta(hours=1))},{'A':SimpleNamespace(price=50)},now,'SPY',120)
    assert prices=={'SPY':270,'A':50}
    assert stale[0]['age_hours']==1 and stale[0]['symbol']=='A'
    assert stale[0]['mark_source']=='observed_close'
    assert e.fresh_common_prices({'SPY':bar(now,270)},{'SPY','A'},now) is None


def test_holiday_weekend_age_is_measured_in_actual_hours(code):
    folder,e=code;now=datetime(2018,5,29,16);observed=datetime(2018,5,25,16)
    prices,stale=e.valuation_prices({'SPY':bar(now,270)}, {'SPY','A'},
        {'A':mark(observed)},{'A':SimpleNamespace(price=50)},now,'SPY',120)
    assert stale[0]['age_hours']==96
    with pytest.raises(RuntimeError,match='A: mark age 96.00h exceeds 8'):
        e.valuation_prices({'SPY':bar(now,270)},{'SPY','A'}, {'A':mark(observed)},
                           {'A':SimpleNamespace(price=50)},now,'SPY',8)


@pytest.mark.parametrize('case,reason',[('unknown','no observed'),('too_old','exceeds'),
    ('future','future observed'),('bad_price','invalid LEAN/observed')])
def test_no_unbounded_unknown_future_or_invalid_mark(code,case,reason):
    folder,e=code;now=datetime(2018,5,29,16)
    timestamps={} if case=='unknown' else {'A':now-timedelta(hours=121) if case=='too_old' else
                                          now+timedelta(hours=1) if case=='future' else now-timedelta(hours=1)}
    timestamps={key:mark(value) for key,value in timestamps.items()}
    sec={'A':SimpleNamespace(price=0 if case=='bad_price' else 50)}
    with pytest.raises(RuntimeError,match='A: '+'.*'+reason):
        e.valuation_prices({'SPY':bar(now,270)},{'SPY','A'},timestamps,sec,now,'SPY',120)


def test_benchmark_cannot_be_marked_stale(code):
    folder,e=code;now=datetime(2018,5,29,16)
    with pytest.raises(RuntimeError,match='Missing fresh benchmark close: SPY'):
        e.valuation_prices({}, {'SPY'}, {'SPY':mark(now-timedelta(hours=1),270.)},
            {'SPY':SimpleNamespace(price=270)},now,'SPY',120)


def test_actual_close_records_nav_and_stale_audit_without_trading(code):
    folder,e=code;tree=ast.parse((folder/'main.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_record_session_close')
    namespace={'fresh_common_prices':e.fresh_common_prices,'valuation_prices':e.valuation_prices,'mark_passive_benchmark':e.mark_passive_benchmark,'json':json}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'actual_valuation_close','exec'),namespace)
    now=datetime(2018,5,29,16);messages=[];stats={}
    obj=SimpleNamespace(time=now,last_eod=None,previous_benchmark=270.,market='SPY',
        benchmark_wealth=300000.,benchmark_dividends=0.,benchmark_idle_cash=0.,benchmark_purchase=None,
        cfg={'execution':{'max_mark_age_hours':120,'final_max_mark_age_hours':8},'end_date':'2026-10-30','run_mode':'backtest'},
        portfolio=SimpleNamespace(values=lambda:[SimpleNamespace(symbol='A',invested=True,quantity=100.)],total_portfolio_value=301000.),
        securities={'A':SimpleNamespace(price=50.)},_observed_marks={'A':mark(now-timedelta(hours=1))},
        valuation_audit={'stale_sessions':0,'stale_marks':0,'max_mark_age_hours':0.},
        strategy_values=[],benchmark_values=[],rf_values=[],pending=None,
        risk_free_interest_rate_model=SimpleNamespace(get_interest_rate=lambda when:.02),
        _next_session_date=lambda after:(pd.Timestamp(after)+pd.Timedelta(days=1)).date(),
        log=messages.append,set_runtime_statistic=lambda k,v:stats.update({k:v}))
    if folder.name.endswith('_funded'):
        obj.cfg['funding']={'nav_credit_tolerance_usd':.01}
        obj._funding=SimpleNamespace(mark_benchmark=lambda *args:300000.,deposit_at_close=lambda *args:0.)
        obj.portfolio.cash_book={'USD':object()};obj.external_flows=[]
    namespace['_record_session_close'](obj,SimpleNamespace(bars={'SPY':bar(now,270.)}))
    assert obj.strategy_values==[(now.date(),301000.)]
    assert obj.valuation_audit['stale_marks']==1 and len(messages)==1
    assert 'VALUATION_STALE_MARKS' in messages[0]
    assert stats['Valuation stale_sessions']=='1'


def test_carried_mark_uses_lean_corporate_action_price_not_old_raw_bar_close(code):
    folder,e=code;now=datetime(2018,5,29,16)
    # Example 2-for-1 split: last trade was 100; engine-adjusted price is 50.
    # LEAN adjusts the holding quantity; the valuation adapter must not reuse 100.
    prices,stale=e.valuation_prices({'SPY':bar(now,270)}, {'SPY','A'},
        {'A':mark(now-timedelta(hours=4))},{'A':SimpleNamespace(price=50)},now,'SPY',120)
    assert prices['A']==50 and stale[0]['mark_price']==50
