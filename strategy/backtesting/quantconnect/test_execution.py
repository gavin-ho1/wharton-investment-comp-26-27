"""Pure self-financing execution and valuation-precondition regression tests."""
from pathlib import Path
import sys
from types import SimpleNamespace
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).parent/'strategy'))
from execution import fee_amount,fresh_common_prices,target_quantities,trade_deltas,required_work_steps


def test_actual_fill_notional_overrides_estimated_security_price():
    assert fee_amount(100,120,100,5)==5
    assert fee_amount(100,120,None,5)==6
    assert fee_amount(-100,120,100,5)==5


def test_explicit_exits_are_sold_before_new_purchases():
    assert trade_deltas({'A':5,'B':4},{'A':8,'C':7})==[('C',-7),('A',-3),('B',4)]


def test_quantities_use_observable_prices_and_leave_cash_for_costs():
    assert target_quantities(1000,{'A':.5,'B':.5},{'A':10,'B':20},.02)=={'A':49,'B':24}


def test_fresh_common_prices_reject_future_and_wait_for_missing_or_stale():
    now=pd.Timestamp('2016-11-01 10:00')
    good=SimpleNamespace(close=10.,end_time=now)
    assert fresh_common_prices({'A':good},['A','B'],now) is None
    old=SimpleNamespace(close=20.,end_time=now-pd.Timedelta(hours=1))
    assert fresh_common_prices({'A':good,'B':old},['A','B'],now) is None
    future=SimpleNamespace(close=20.,end_time=now+pd.Timedelta(hours=1))
    with pytest.raises(ValueError,match='Future'):
        fresh_common_prices({'A':good,'B':future},['A','B'],now)


def test_bounded_queue_required_work_accounts_for_prices_and_allocation():
    assert required_work_steps(96,1)==98
    assert required_work_steps(96,2)==50


def test_market_orders_wait_for_common_bars_and_never_run_on_signal_day():
    from test_strategy import queued_worker
    obj=queued_worker();obj.pending={'A':1.};obj.clock='CLOCK'
    obj.time=pd.Timestamp('2016-10-31 13:00')
    obj.market_order=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No same-day orders'))
    obj._execute_pending(SimpleNamespace(bars={}))
    assert obj.pending is not None


def test_close_valuation_includes_last_ten_minutes_and_avoids_stale_holdings():
    from test_strategy import queued_worker
    obj=queued_worker();obj._formation_work=None;obj.pending=None
    obj.market='SPY';obj.clock='CLOCK';obj.previous_benchmark=100.
    obj.benchmark_dividends=0.;obj.benchmark_wealth=100.;obj.last_eod=None
    obj.strategy_values=[];obj.benchmark_values=[];obj.rf_values=[];obj.submitted=0
    obj.risk_free_interest_rate_model=SimpleNamespace(get_interest_rate=lambda t:.02)
    class Portfolio(dict):total_portfolio_value=110.
    obj.portfolio=Portfolio({'A':SimpleNamespace(symbol='A',invested=True)})
    obj.time=pd.Timestamp('2016-10-31 15:50')
    obj.on_data(SimpleNamespace(dividends={},bars={'CLOCK':SimpleNamespace(end_time=obj.time,close=100.)}))
    assert not obj.strategy_values
    obj.time=pd.Timestamp('2016-10-31 16:00')
    bars={k:SimpleNamespace(end_time=obj.time,close=v) for k,v in [('CLOCK',100.),('SPY',110.),('A',11.)]}
    obj.on_data(SimpleNamespace(dividends={},bars=bars))
    assert obj.strategy_values[-1][1]==110.
    assert obj.benchmark_values[-1][1]==pytest.approx(110.)
    obj.last_eod=None
    bars['A'].end_time=pd.Timestamp('2016-10-31 15:00')
    with pytest.raises(RuntimeError,match='aligned session-close'):
        obj._record_session_close(SimpleNamespace(bars=bars))
