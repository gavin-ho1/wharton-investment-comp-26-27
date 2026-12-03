"""Local tests of cloud-independent logic; not a LEAN/cloud performance run."""
from pathlib import Path
from copy import deepcopy
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

CLOUD=Path(__file__).parent/'strategy'
sys.path.insert(0,str(CLOUD))
from strategy_config import CONFIG
from config_validation import validate_config
from portfolio import joint_allocation,allocate
from fundamentals import collect_statements,MissingData,number
from performance import summarize
import bs_math
import ep_math


def test_config_strict_nested_and_no_fallback():
    validate_config(deepcopy(CONFIG))
    for action in ['missing','unknown']:
        cfg=deepcopy(CONFIG)
        if action=='missing':
            del cfg['allocation']['views']
        else:
            cfg['allocation']['vies']=[]
        with pytest.raises(ValueError,match='allocation'):
            validate_config(cfg)


def test_joint_solver_uses_cross_sector_covariances():
    names=list('abcd')
    mu=pd.Series([.08,.10,.07,.09],index=names)
    S=pd.DataFrame(np.diag([.03,.04,.05,.04]),index=names,columns=names)
    labels=pd.Series(['A','A','B','B'],index=names)
    budgets=pd.Series({'A':.5,'B':.5})
    upper=pd.Series(.5,index=names);lower=pd.Series(.01,index=names)
    w0=joint_allocation(mu,S,labels,budgets,upper,lower)
    S.loc['b','d']=S.loc['d','b']=.025
    w1=joint_allocation(mu,S,labels,budgets,upper,lower)
    assert (w1-w0).abs().max()>.03
    for w in [w0,w1]:
        assert np.allclose(w.groupby(labels).sum(),budgets,atol=1e-9)
        assert abs(w.sum()-1)<1e-9


def test_heterogeneous_proxy_cap_and_infeasible_bounds():
    names=list('abc')
    m=pd.Series([.1,.11,.08],index=names)
    S=pd.DataFrame(np.diag([.04,.05,.02]),index=names,columns=names)
    labels=pd.Series(['Tech','Tech','ETF'],index=names)
    b=pd.Series({'Tech':.7,'ETF':.3})
    caps=pd.Series([.4,.4,.3],index=names)
    w=joint_allocation(m,S,labels,b,caps,pd.Series(.01,index=names))
    assert abs(w['c']-.3)<1e-9
    with pytest.raises(ValueError,match='Infeasible'):
        joint_allocation(m,S,labels,b,caps*.5,pd.Series(.01,index=names))


def test_native_bates_and_jorion_parity():
    from backtesting.allocation import module
    original=module(Path(__file__).resolve().parents[2]/'asset-allocation/bayes_stein.py','_qc_test_original_bs')
    rng=np.random.default_rng(31)
    r=pd.DataFrame(rng.normal(.0003,.012,(600,4)),columns=list('abcd'))
    a=bs_math.calibrate_bates(r,252,4.,.94)
    b=original.calibrate_bates(r,252,4.,.94)
    pd.testing.assert_frame_equal(a,b)
    c,_=bs_math.ledoit_wolf_correlation(r)
    x=bs_math.simulate_bates(a,c.values,np.full(4,.08),252,1,10,3,None,True,False)
    y=original.simulate_bates(b,c.values,np.full(4,.08),252,1,10,3,None,True,False)
    assert np.array_equal(x['cov'],y['cov'])
    cov=pd.DataFrame(x['cov'],index=r.columns,columns=r.columns)
    mu=pd.Series(x['mean_annual'],index=r.columns)
    xm,xt,xp=bs_math.bayes_stein(mu,cov,len(r),'jorion')
    ym,yt,yp=original.bayes_stein(mu,cov,len(r),'jorion')
    pd.testing.assert_series_equal(xm,ym)
    assert (xt,xp)==(yt,yp)


def test_future_history_rows_never_read(monkeypatch):
    import fundamentals
    cutoff=pd.Timestamp('2016-10-31')
    rows=[SimpleNamespace(EndTime=pd.Timestamp('2016-10-25')),
          SimpleNamespace(EndTime=pd.Timestamp('2020-01-01'))]
    calls=[]
    def snap(row,cfg,observed):
        calls.append(observed)
        assert observed<cutoff
        return {'period_end':pd.Timestamp('2015-12-31'),'available_at':pd.Timestamp('2016-02-01'),'form':'10-K'}
    monkeypatch.setattr(fundamentals,'metadata',lambda row,cfg,t:(pd.Timestamp('2015-12-31'),pd.Timestamp('2016-02-01'),'10-K'))
    monkeypatch.setattr(fundamentals,'dated_metadata',lambda row,p,t,age:(pd.Timestamp('2015-12-31'),pd.Timestamp('2016-02-01'),'10-K'))
    monkeypatch.setattr(fundamentals,'reference_snapshot',snap)
    monkeypatch.setattr(fundamentals,'annual_snapshot',snap)
    annual,ttm=collect_statements(rows,CONFIG,cutoff)
    assert len(calls)==2 and len(annual)==len(ttm)==1


def test_missing_period_does_not_become_zero():
    class EmptyPeriod:
        def HasPeriodValue(self,period):return False
        def GetPeriodValue(self,period):raise AssertionError('Must not read missing period')
    with pytest.raises(MissingData,match='missing_period'):
        number(SimpleNamespace(x=EmptyPeriod()),'x','TwelveMonths')


def test_future_allocation_price_is_rejected():
    idx=pd.date_range('2016-10-28',periods=4)
    p=pd.DataFrame({'a':[100.,101.,102.,103.]},index=idx)
    with pytest.raises(ValueError,match='cutoff'):
        allocate(p,pd.Series({'a':'Tech'}),set(),p.a,.02,pd.Timestamp('2016-10-31'),CONFIG)


def test_realized_stats_include_initial_capital_and_drawdown():
    c=deepcopy(CONFIG);c['start_date']='2016-01-01';c['initial_cash']=100
    obs=[('2016-01-04',90),('2016-01-05',99),('2017-01-01',110)]
    result=summarize(obs,[0.,0.,0.],c)
    assert result['max_drawdown']==pytest.approx(-.1)
    assert result['total_return']==pytest.approx(.1)
    assert .099<result['CAGR']<.101


def test_uploaded_files_below_cloud_limit_and_parse():
    import ast
    for p in CLOUD.glob('*.py'):
        assert p.stat().st_size<32000,p.name
        ast.parse(p.read_text())


def test_full_cloud_allocator_native_smoke():
    """Small MC counts for code wiring, not production parameter/results claims."""
    cfg=deepcopy(CONFIG)
    a=cfg['allocation']
    a.update(sector_paths=64,sector_chunk=32,correlation_paths=64,correlation_iterations=1,bates_paths=16,bates_years=1)
    rng=np.random.default_rng(77)
    idx=pd.bdate_range('2006-10-30','2016-10-28')
    common=rng.normal(.00025,.007,(len(idx),1))
    names=[f'S{i:02d}' for i in range(40)]+['SPY','XLK','ITA']
    r=common+rng.normal(.0001,.01,(len(idx),len(names)))
    px=pd.DataFrame(100*np.exp(np.cumsum(r,axis=0)),index=idx,columns=names)
    labels=pd.Series({n:['Information Technology','Industrials','Health Care','Financials'][i//10]
                     for i,n in enumerate(names[:40])})
    for ticker,sector in cfg['proxies'].items():labels.loc[ticker]=sector
    weights,diagnostics=allocate(px,labels,set(cfg['proxies']),px.SPY,.02,pd.Timestamp('2016-10-31'),cfg)
    assert weights.sum()==pytest.approx(1,abs=1e-8)
    assert weights[names[:40]].max()<=a['holding_cap']+1e-8
    assert weights[['SPY','XLK','ITA']].max()<=a['proxy_cap']+1e-8
    assert weights.groupby(labels).sum().max()<=a['sector_cap']+1e-8
    assert np.allclose(weights.groupby(labels).sum().sort_index(),pd.Series(diagnostics['sector_weights']).sort_index())


def test_five_year_normalized_ROE_reconstructed_from_six_dated_reports():
    from fundamentals import features
    cfg=deepcopy(CONFIG)
    idx=pd.bdate_range('2006-10-30','2016-10-28')
    rng=np.random.default_rng(8)
    market=pd.Series(100*np.exp(np.cumsum(rng.normal(.0002,.01,len(idx)))),index=idx)
    prices=market*np.exp(np.cumsum(rng.normal(0,.002,len(idx))))
    annual=pd.DataFrame({'period_end':pd.to_datetime([f'{y}-12-31' for y in range(2010,2016)]),
        'normalized_net_income':[20.]*6,'equity':[100.]*6,'revenue':[200.,220.,240.,260.,280.,300.],
        'operating_cash_flow':[40.]*6,'capital_expenditures':[-10.]*6,'diluted_eps':[1.,1.1,1.2,1.3,1.4,1.5]})
    current={'period_end':pd.Timestamp('2016-06-30'),'market_cap':6e9,'operating_cash_flow':1e9,
             'capital_expenditures':-1e8,'normalized_net_income':4e8,'revenue':3e9,'assets':2e9,
             'equity':1e9,'quick_ratio':1.125,'total_debt':2e8,'current_assets':1e9,'inventory':1e8,'current_liabilities':8e8,
             'tangible_book':5e8,'net_income':3e8,'gross_profit':1.5e9,'cash':1e8,
             'short_term_investments':1e7,'ebitda':6e8}
    prior=pd.DataFrame({'period_end':[pd.Timestamp('2015-06-30')],'revenue':[2.5e9],'assets':[1.8e9]})
    result=features(current,annual,prior,prices,market,.02,pd.Timestamp('2016-10-31'),cfg)
    assert result['normalized_roe_5y']==pytest.approx(.2)
    assert result['revenue_growth_1y']==pytest.approx(.2)
    assert result['normalized_pe']==pytest.approx(15.)
    annual.loc[annual.index[-1],'normalized_net_income']=np.nan
    with pytest.raises(MissingData,match='ROE'):
        features(current,annual,prior,prices,market,.02,pd.Timestamp('2016-10-31'),cfg)


def test_current_filing_cannot_have_future_release_date():
    from fundamentals import metadata
    class Field:
        def __init__(self,v):self.v=v
        def HasPeriodValue(self,p):return True
        def GetPeriodValue(self,p):return self.v
    row=SimpleNamespace(FinancialStatements=SimpleNamespace(
        FileDate=Field(pd.Timestamp('2017-01-01')),
        PeriodEndingDate=Field(pd.Timestamp('2016-06-30')),FormType=Field('10-Q')))
    with pytest.raises(MissingData,match='filing_date'):
        metadata(row,CONFIG,pd.Timestamp('2016-10-31'))


def test_documented_morningstar_sector_translation():
    assert CONFIG['sector_codes']['205']=='Consumer Staples'
    assert CONFIG['sector_codes']['207']=='Utilities'
    assert CONFIG['sector_codes']['308']=='Communication Services'


def cloud_class_without_lean():
    """Compile actual callback methods against an inert base, no engine simulation."""
    import ast,json
    tree=ast.parse((CLOUD/'main.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    from collections import Counter
    from time import perf_counter
    namespace={'QCAlgorithm':object,'json':json,'pd':pd,'np':np,'math':__import__('math'),
        'Counter':Counter,'perf_counter':perf_counter,'MissingData':MissingData,
        'Universe':SimpleNamespace(UNCHANGED='UNCHANGED'),
        'Resolution':SimpleNamespace(DAILY='DAILY'),
        'DataNormalizationMode':SimpleNamespace(SCALED_RAW='SCALED_RAW',RAW='RAW')}
    import fundamentals
    from factor_math import screen_failures,rank
    from datetime import timedelta
    from execution import fee_amount,fresh_common_prices,target_quantities,trade_deltas,required_work_steps
    namespace.update({'screen_failures':screen_failures,'rank':rank,'timedelta':timedelta,
        'fee_amount':fee_amount,'fresh_common_prices':fresh_common_prices,'target_quantities':target_quantities,
        'trade_deltas':trade_deltas,'required_work_steps':required_work_steps})
    namespace.update({name:getattr(fundamentals,name) for name in ['value','number','snapshot','cheap_screen','collect_statements','features']})
    namespace['Fundamental']=type('Fundamental',(),{})
    namespace['Split']=type('Split',(),{})
    namespace['SplitType']=SimpleNamespace(SPLIT_OCCURRED='SPLIT_OCCURRED')
    namespace['OrderStatus']=SimpleNamespace(INVALID='INVALID',SUBMITTED='SUBMITTED',FILLED='FILLED')
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'cloud_callbacks','exec'),namespace)
    return namespace['GlanceHistoricalStrategy']


def test_cleanup_preserves_failed_initialization_without_reading_partial_state():
    obj=cloud_class_without_lean()();obj._formation_work=None;obj.preflight_complete=False
    messages=[];stats={}
    obj.debug=messages.append
    obj.set_runtime_statistic=lambda k,v:stats.update({k:v})
    obj.replay_initialized=False;obj.replay_phase='initializing';obj.replay_failure=None
    obj.submitted=0;obj.completed_orders=0;obj.time=pd.Timestamp('2016-10-31')
    obj.on_end_of_algorithm()
    assert messages[0].startswith('REPLAY_INCOMPLETE ')
    assert 'INCOMPLETE' in stats['Replay status']


def test_selection_failure_is_reraised_unchanged_and_cleanup_does_not_mask_it():
    obj=cloud_class_without_lean()();obj._formation_work=None;obj.preflight_complete=False
    messages=[]
    obj.debug=messages.append;obj.set_runtime_statistic=lambda k,v:None
    obj.cfg=deepcopy(CONFIG)
    obj.replay_phase='benchmark_history';obj.replay_initialized=True
    obj.submitted=0;obj.completed_orders=0;obj.decisions=list(range(10))
    obj.strategy_values=[];obj.pending=None;obj.time=pd.Timestamp('2016-10-31')
    root=TypeError('test original history binding failure')
    def fail(rows):raise root
    obj._select_at_date=fail
    with pytest.raises(TypeError) as caught:obj._select([])
    assert caught.value is root
    obj.on_end_of_algorithm()
    assert messages[0]=='REPLAY_FAILURE phase=benchmark_history exception=TypeError'
    assert messages[1].startswith('REPLAY_INCOMPLETE ')


def test_full_formation_count_is_not_completion_if_run_stopped_a_year_early():
    obj=cloud_class_without_lean()();obj._formation_work=None;obj.preflight_complete=False
    messages=[]
    obj.debug=messages.append;obj.set_runtime_statistic=lambda k,v:None
    obj.cfg=deepcopy(CONFIG);obj.replay_initialized=True;obj.replay_failure=None
    obj.replay_phase='holding_portfolio';obj.submitted=10;obj.completed_orders=100
    obj.decisions=list(range(10));obj.strategy_values=[1,2];obj.pending=None
    obj.time=pd.Timestamp('2025-11-01')
    obj.on_end_of_algorithm()
    assert messages[0].startswith('REPLAY_INCOMPLETE ')


@pytest.mark.parametrize('reported',[100.,-100.,0.])
def test_capex_sign_conversion_preserves_spending_magnitude(reported):
    from fundamentals import capex_cash_outflow
    cash_flow=capex_cash_outflow(reported)
    assert cash_flow==-abs(reported)
    assert 500+cash_flow==500-abs(reported)


def morningstar_row(capex):
    """Real field shape, with vendor-positive capital spending and matching dates."""
    class Field:
        def __init__(self,value):self.value=value
        def HasPeriodValue(self,period):return True
        def GetPeriodValue(self,period):return self.value
    def group(**fields):return SimpleNamespace(**{k:Field(v) for k,v in fields.items()})
    end=pd.Timestamp('2016-06-30');release=pd.Timestamp('2016-08-01')
    row=SimpleNamespace(MarketCap=6e9,
        FinancialStatements=SimpleNamespace(PeriodEndingDate=Field(end),FileDate=Field(release),FormType=Field('10-Q'),
            IncomeStatement=group(NormalizedIncome=4e8,NetIncome=3e8,TotalRevenue=3e9,GrossProfit=1.5e9,EBITDA=6e8),
            CashFlowStatement=group(OperatingCashFlow=5e8,CapitalExpenditure=capex),
            BalanceSheet=group(TotalAssets=2e9,TotalEquity=1e9,TotalDebt=2e8,CashAndCashEquivalents=1e8,
                OtherShortTermInvestments=1e7,ShortTermInvestmentsAvailableForSale=0.,ShortTermInvestmentsHeldToMaturity=0.,ShortTermInvestmentsTrading=0.,CurrentAssets=1e9,Inventory=1e8,CurrentLiabilities=8e8,TangibleBookValue=5e8)),
        EarningReports=group(DilutedEPS=1.5,PeriodEndingDate=end,FileDate=release),
        OperationRatios=group(QuickRatio=1.125))
    class ComponentDate:
        def __init__(self,key):self.key=key
        def HasPeriodValue(self,p):return True
        def GetPeriodValue(self,p):return getattr(row.FinancialStatements,self.key).GetPeriodValue(p)
    for family,file_field in [('IncomeStatement','ISFileDate'),('CashFlowStatement','CFFileDate'),('BalanceSheet','BSFileDate')]:
        component=getattr(row.FinancialStatements,family)
        component.PeriodEndingDate=ComponentDate('PeriodEndingDate')
        setattr(component,file_field,ComponentDate('FileDate'))
    return row


@pytest.mark.parametrize('reported',[1e8,-1e8])
def test_vendor_capex_passes_valid_screen_and_snapshot_normalizes(reported):
    from fundamentals import cheap_screen,snapshot
    cutoff=pd.Timestamp('2016-10-31')
    row=morningstar_row(reported)
    assert cheap_screen(row,CONFIG,cutoff)
    out=snapshot(row,CONFIG,cutoff)
    assert out['capital_expenditures']==-1e8
    assert out['operating_cash_flow']+out['capital_expenditures']==4e8


def test_capex_is_subtracted_when_it_exceeds_operating_cash_flow():
    from fundamentals import cheap_screen
    # Adding positive capex would incorrectly pass this negative-FCF company.
    assert not cheap_screen(morningstar_row(7e8),CONFIG,pd.Timestamp('2016-10-31'))


def test_missing_capex_still_excludes_instead_of_assuming_zero():
    from fundamentals import cheap_screen
    row=morningstar_row(1e8)
    row.FinancialStatements.CashFlowStatement.CapitalExpenditure.HasPeriodValue=lambda period:False
    with pytest.raises(MissingData,match='CapitalExpenditure'):
        cheap_screen(row,CONFIG,pd.Timestamp('2016-10-31'))


def set_period_metadata(row,quarter_end,annual_end):
    class PeriodField:
        def __init__(self,values):self.values=values
        def HasPeriodValue(self,p):return p in self.values
        def GetPeriodValue(self,p):return self.values[p]
    row.FinancialStatements.PeriodEndingDate=PeriodField({'ThreeMonths':pd.Timestamp(quarter_end),'TwelveMonths':pd.Timestamp(annual_end)})
    row.FinancialStatements.FileDate=PeriodField({'ThreeMonths':pd.Timestamp('2016-08-01'),'TwelveMonths':pd.Timestamp('2016-02-15')})
    row.FinancialStatements.FormType=PeriodField({'ThreeMonths':'10-Q','TwelveMonths':'10-K'})
    return row


def test_twelve_month_feed_keeps_its_own_endpoint_when_quarter_is_newer():
    from fundamentals import snapshot,annual_snapshot
    row=set_period_metadata(morningstar_row(1e8),'2016-06-30','2015-12-31')
    current=snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))
    assert current['period_end']==pd.Timestamp('2015-12-31')
    assert current['available_at']==pd.Timestamp('2016-02-15')
    assert annual_snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))['period_end']==current['period_end']


def test_annual_ROE_history_does_not_require_inventory_or_debt_fields():
    from fundamentals import annual_snapshot
    row=morningstar_row(1e8)
    row.FinancialStatements.FormType.value='10-K'
    bs=row.FinancialStatements.BalanceSheet
    del bs.Inventory
    del bs.OtherShortTermInvestments
    del bs.TotalDebt
    record=annual_snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))
    assert record['normalized_net_income']==4e8
    assert record['equity']==1e9
    assert record['capital_expenditures']==-1e8


def test_annual_EPS_period_mismatch_omits_optional_factor_only():
    from fundamentals import annual_snapshot
    row=morningstar_row(1e8)
    row.FinancialStatements.FormType.value='10-K'
    row.EarningReports.PeriodEndingDate.value=pd.Timestamp('2015-12-31')
    out=annual_snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))
    assert np.isnan(out['diluted_eps'])
    assert out['normalized_net_income']==4e8


def test_known_vendor_exchange_aliases_and_unknowns():
    assert {'NYSE','NYS','AMEX','ASE','ARCA','ARCX','NAS','BATS'}<=set(CONFIG['reference_exchange_codes'])
    assert not {'None','OTCM','TSX','LSE'}&set(CONFIG['reference_exchange_codes'])


def test_distinct_filing_capture_ignores_duplicate_days_and_accepts_later_filing(monkeypatch):
    import fundamentals
    rows=[SimpleNamespace(EndTime=pd.Timestamp(x)) for x in ['2016-08-02','2016-08-03','2016-09-02']]
    calls=[]
    end=pd.Timestamp('2015-12-31')
    def meta(row,*args):
        released=pd.Timestamp('2016-08-01' if row.EndTime.month==8 else '2016-09-01')
        return end,released,'10-K'
    def reader(row,cfg,cutoff):
        e,release,form=meta(row)
        calls.append(cutoff)
        return {'period_end':e,'available_at':release,'form':form}
    monkeypatch.setattr(fundamentals,'metadata',meta)
    monkeypatch.setattr(fundamentals,'dated_metadata',meta)
    monkeypatch.setattr(fundamentals,'annual_snapshot',reader)
    monkeypatch.setattr(fundamentals,'reference_snapshot',reader)
    annual,ttm=collect_statements(rows,CONFIG,pd.Timestamp('2016-10-31'))
    assert len(calls)==4
    assert annual.available_at.iloc[0]==pd.Timestamp('2016-09-01')
    assert ttm.available_at.iloc[0]==pd.Timestamp('2016-09-01')


def test_real_adapter_collects_six_annual_reports_without_relabeling_newer_quarter():
    from fundamentals import features,snapshot
    rows=[]
    for year in range(2010,2016):
        row=morningstar_row(1e8)
        end=pd.Timestamp(f'{year}-12-31');release=pd.Timestamp(f'{year+1}-02-01')
        row.FinancialStatements.PeriodEndingDate.value=end
        row.FinancialStatements.FileDate.value=release
        row.FinancialStatements.FormType.value='10-K'
        row.EarningReports.PeriodEndingDate.value=end
        row.EarningReports.FileDate.value=release
        row.EndTime=release+pd.Timedelta(days=1)
        rows.append(row)
    for year in [2015,2016]:
        row=set_period_metadata(morningstar_row(1e8),f'{year}-06-30',f'{year-1}-12-31')
        row.FinancialStatements.FileDate.values={'ThreeMonths':pd.Timestamp(f'{year}-08-01'),
                                                'TwelveMonths':pd.Timestamp(f'{year}-02-01')}
        row.EndTime=pd.Timestamp(f'{year}-08-02')
        rows.append(row)
    rows.sort(key=lambda row:row.EndTime)
    cutoff=pd.Timestamp('2016-10-31')
    annual,ttm=collect_statements(rows,CONFIG,cutoff)
    assert len(annual)==6
    assert annual.period_end.iloc[-1]==pd.Timestamp('2015-12-31')
    assert ttm.period_end.iloc[-1]==pd.Timestamp('2015-12-31')
    current=snapshot(rows[-1],CONFIG,cutoff);current['market_cap']=6e9
    rng=np.random.default_rng(3)
    idx=pd.bdate_range('2006-10-30','2016-10-28')
    market=pd.Series(100*np.exp(np.cumsum(rng.normal(.0002,.01,len(idx)))),index=idx)
    v=features(current,annual,ttm,market,market,.02,cutoff,CONFIG)
    assert v['normalized_roe_5y']==pytest.approx(.4)
    assert v['fcf_margin_5y']==pytest.approx(4e8/3e9)
    assert v['revenue_growth_1y']==pytest.approx(0)


def queued_worker(candidates=3):
    obj=cloud_class_without_lean()();obj.cfg=deepcopy(CONFIG)
    obj.time=pd.Timestamp('2016-10-31 09:31')
    obj.formation_date=obj.time.date();obj._last_work_time=None;obj.replay_failure=None
    obj.debug=lambda message:None
    obj._close_for_day=lambda:pd.Timestamp('2016-10-31 16:00')
    obj._work_minutes_before_deadline=lambda:388
    obj._formation_work={'cutoff':pd.Timestamp('2016-10-31'),'phase':'candidates',
        'cursor':0,'candidates':list(range(candidates)),'rows':[]}
    return obj


def test_worker_limits_each_actual_time_step_and_deduplicates_callbacks():
    obj=queued_worker(3);seen=[]
    obj._process_candidate=lambda work,candidate:seen.append((candidate,work['cutoff']))
    obj._advance_formation()
    obj._advance_formation()
    assert seen==[(0,pd.Timestamp('2016-10-31'))]
    assert obj._formation_work['cursor']==1
    obj.time+=pd.Timedelta(minutes=1)
    obj._advance_formation()
    assert len(seen)==2 and seen[-1][0]==1
    obj.time+=pd.Timedelta(minutes=1)
    obj._advance_formation()
    assert obj._formation_work['phase']=='allocation'
    assert len(seen)==3
    finished=[]
    obj._finish_formation=lambda work:finished.append(work['cutoff'])
    obj.time+=pd.Timedelta(minutes=1)
    obj._advance_formation()
    assert finished==[pd.Timestamp('2016-10-31')]


def test_worker_refuses_next_day_data_and_deadline_spillover():
    obj=queued_worker()
    obj.time=pd.Timestamp('2016-11-01 09:31')
    with pytest.raises(RuntimeError,match='spilled'):
        obj._advance_formation()
    obj.time=pd.Timestamp('2016-10-31 15:59')
    with pytest.raises(RuntimeError,match='unfinished before same-day'):
        obj._advance_formation()


def test_bulk_price_history_uses_one_request_and_drops_cutoff_day():
    obj=queued_worker()
    obj._formation_work=None;obj.preflight_complete=False
    calls=[]
    times=pd.to_datetime(['2016-10-27 16:00','2016-10-28 16:00','2016-10-31 16:00'])
    index=pd.MultiIndex.from_product([['A','B'],times],names=['symbol','time'])
    frame=pd.DataFrame({'close':[100.,101.,999.,200.,202.,999.]},index=index)
    def history(*args,**kwargs):
        calls.append((args,kwargs));return frame
    obj.history=history
    cutoff=pd.Timestamp('2016-10-31')
    prices=obj._price_histories({'one':'A','two':'B'},pd.Timestamp('2006-10-31'),cutoff,'SCALED_RAW')
    assert len(calls)==1 and set(calls[0][0][0])=={'A','B'}
    assert calls[0][0][2]==cutoff.to_pydatetime()
    assert all(p.index.max()<cutoff for p in prices.values())
    assert list(prices['one'])==[100.,101.]
    assert list(prices['two'])==[200.,202.]


def test_runtime_queue_settings_required_and_strict():
    cfg=deepcopy(CONFIG);del cfg['runtime']['candidates_per_step']
    with pytest.raises(ValueError,match='candidates_per_step'):validate_config(cfg)
    cfg=deepcopy(CONFIG);cfg['runtime']['candidates_per_step']=0
    with pytest.raises(ValueError,match='candidates_per_step'):validate_config(cfg)


def test_worker_exception_retains_original_error():
    obj=queued_worker();obj.replay_phase='historical_stock_screen'
    root=ValueError('candidate processing failure')
    def fail(work,candidate):raise root
    obj._process_candidate=fail
    with pytest.raises(ValueError) as caught:obj._advance_formation()
    assert caught.value is root
    assert obj.replay_failure=='ValueError'


def freeze_one_candidate():
    obj=queued_worker();obj._formation_work=None;obj.preflight_complete=False;obj._universe_refresh=None
    obj.time=pd.Timestamp('2016-10-31');obj.next_formation=0
    obj.decisions=[obj.time.date()];obj.pending=None
    row=morningstar_row(1e8)
    row.has_fundamental_data=True
    row.CompanyReference=SimpleNamespace(PrimaryExchangeID='NYSE',CountryId='USA',CompanyId='COMPANY1')
    row.AssetClassification=SimpleNamespace(MorningstarSectorCode=311)
    row.symbol=SimpleNamespace(id='SECURITY1',value='TEST')
    def prohibited_history(*args,**kwargs):raise AssertionError('Universe callback must not fetch history')
    obj.history=prohibited_history
    symbols=obj._select_at_date([row])
    assert symbols==[row.symbol]
    return obj,row


def test_universe_freezes_fundamental_primitives_without_history_calls():
    obj,row=freeze_one_candidate()
    row.FinancialStatements.IncomeStatement.NormalizedIncome.value=9e9
    row.CompanyReference.CompanyId='CHANGED_LATER'
    row.AssetClassification.MorningstarSectorCode=206
    candidate=obj._formation_work['candidates'][0]
    assert candidate['current']['normalized_net_income']==4e8
    assert candidate['company']=='COMPANY1'
    assert candidate['sector']=='Information Technology'
    assert obj._formation_work['cutoff']==pd.Timestamp('2016-10-31')


def test_candidate_history_requests_stay_at_frozen_cutoff_as_engine_time_advances():
    obj,row=freeze_one_candidate()
    obj.time=pd.Timestamp('2016-10-31 13:31')
    work=obj._formation_work
    idx=pd.bdate_range('2006-10-30','2016-10-28')
    price=pd.Series(np.linspace(50,100,len(idx)),index=idx)
    work.update(prices={'SECURITY1':price},market=price,rf=.02)
    requests=[]
    class History:
        def __getitem__(self,kind):
            def request(symbol,start,end):
                requests.append((kind,start,end));return []
            return request
    obj.history=History()
    namespace=obj._process_candidate.__func__.__globals__
    annual=pd.DataFrame({'period_end':pd.to_datetime([f'{y}-12-31' for y in range(2010,2016)])})
    namespace['collect_statements']=lambda history,cfg,cutoff:(annual,pd.DataFrame())
    seen=[]
    def feat(current,annual,ttm,prices,market,rf,cutoff,cfg):
        seen.append((dict(current),cutoff));return {'dummy_feature':1}
    namespace['features']=feat
    namespace['screen_failures']=lambda v,cfg:[]
    obj._process_candidate(work,work['candidates'][0])
    assert len(requests)==2
    assert all(end==pd.Timestamp('2016-10-31').to_pydatetime() for kind,start,end in requests)
    assert seen[0][1]==pd.Timestamp('2016-10-31')
    assert seen[0][0]['normalized_net_income']==4e8
    assert len(work['rows'])==1


def test_next_session_execution_sells_before_buys_at_fresh_common_closes():
    obj=queued_worker();obj._formation_work=None;obj.preflight_complete=False;obj.clock='CLOCK'
    obj.time=pd.Timestamp('2016-11-01 10:00');obj.pending={'A':.5,'B':.5};obj.submitted=0
    obj.transactions=SimpleNamespace(get_open_orders=lambda:[])
    class Portfolio(dict):
        total_portfolio_value=1000.
        cash=300.
    obj.portfolio=Portfolio({s:SimpleNamespace(quantity=q,invested=q>0,symbol=s) for s,q in [('A',70),('B',0)]})
    obj.securities={s:SimpleNamespace(is_tradable=True,has_data=True,price=p) for s,p in [('A',10),('B',20)]}
    bars={s:SimpleNamespace(end_time=obj.time,close=p) for s,p in [('A',10),('B',20)]}
    orders=[]
    def submit(symbol,quantity,asynchronous,tag):
        assert asynchronous is False
        price=bars[symbol].close
        assert quantity<0 or obj.portfolio.cash>=quantity*price
        obj.portfolio.cash-=quantity*price
        obj.portfolio[symbol].quantity+=quantity
        orders.append((symbol,quantity))
        return SimpleNamespace(status='FILLED')
    obj.market_order=submit
    obj._execute_pending(SimpleNamespace(bars=bars))
    assert orders==[('A',-21),('B',24)]
    assert obj.pending is None and obj.submitted==1


def test_size_screen_short_circuits_expensive_statement_reads():
    from fundamentals import cheap_screen
    row=SimpleNamespace(MarketCap=1e9)
    assert cheap_screen(row,CONFIG,pd.Timestamp('2016-10-31')) is False


@pytest.mark.parametrize('available,expected',[(27,27),(40,40),(65,40)])
def test_up_to_40_selects_available_ranked_names_without_padding(available,expected):
    obj=queued_worker()
    ranked=pd.DataFrame({'final_score':np.arange(available,0,-1)},index=[f'S{i}' for i in range(available)])
    selected=obj._select_ranked_holdings(ranked)
    assert len(selected)==expected
    assert list(selected.index)==list(ranked.index[:expected])
    pd.testing.assert_frame_equal(selected,ranked.head(expected))


def test_optional_strict_count_policy_still_halts_and_empty_pool_never_passes():
    obj=queued_worker();obj.cfg['ranking']['selection_policy']='require_top_n'
    ranked=pd.DataFrame({'final_score':[1.,.5]},index=['a','b'])
    with pytest.raises(RuntimeError,match='strict top_n'):
        obj._select_ranked_holdings(ranked)
    obj.cfg['ranking']['selection_policy']='up_to_top_n'
    with pytest.raises(RuntimeError,match='No rankable'):
        obj._select_ranked_holdings(ranked.iloc[:0])


def test_selection_policy_is_explicit_required_config():
    cfg=deepcopy(CONFIG);del cfg['ranking']['selection_policy']
    with pytest.raises(ValueError,match='selection_policy'):validate_config(cfg)
    cfg=deepcopy(CONFIG);cfg['ranking']['selection_policy']='relax_screen_to_fill'
    with pytest.raises(ValueError,match='selection_policy'):validate_config(cfg)


def passing_screen_values():
    return {'normalized_roe_5y':.2,'fcf_margin_1y':.1,'fcf_margin_5y':.1,
        'equity_multiplier':2.,'debt_equity':.5,'quick_ratio':1.,'screen_beta':1.,
        'normalized_pe':20.,'revenue_growth_1y':.15,'market_cap_usd':6e9}


def test_failure_diagnostics_count_rejected_companies_once_and_overlapping_rules():
    from collections import Counter
    obj=queued_worker();counts=Counter()
    v=passing_screen_values()
    assert not obj._record_screen_failures(v,counts)
    assert not counts
    v.update(normalized_roe_5y=np.nan,revenue_growth_1y=.01,screen_beta=.2)
    assert obj._record_screen_failures(v,counts)
    assert counts['full_screen_failed']==1
    rules={k:n for k,n in counts.items() if k.startswith('rule_failure:')}
    assert len(rules)==3 and sum(rules.values())==3
    assert any('normalized_roe_5y' in k and 'missing_or_nonfinite' in k for k in rules)
    assert any('revenue_growth_1y' in k and 'threshold' in k for k in rules)


def test_native_ranking_consolidates_share_classes_before_count_policy():
    from factor_math import rank
    rows=[]
    for i in range(29):
        v={k:1.+i*.01 for k in CONFIG['ranking']['directions']}
        v.update(security_id=f'S{i:02d}',company_id=f'C{i%27:02d}')
        rows.append(v)
    ranked=rank(pd.DataFrame(rows).set_index('security_id'),CONFIG)
    assert len(ranked)==27
    obj=queued_worker()
    selected=obj._select_ranked_holdings(ranked)
    assert len(selected)==27 and selected.company_id.nunique()==27


def test_native_allocator_handles_27_stock_book_with_same_caps_and_sector_equalities():
    cfg=deepcopy(CONFIG);a=cfg['allocation']
    a.update(sector_paths=64,sector_chunk=32,correlation_paths=64,correlation_iterations=1,bates_paths=16,bates_years=1)
    rng=np.random.default_rng(47)
    idx=pd.bdate_range('2006-10-30','2016-10-28')
    names=[f'S{i:02d}' for i in range(27)]+['SPY','XLK','ITA']
    common=rng.normal(.00025,.007,(len(idx),1))
    ret=common+rng.normal(.0001,.01,(len(idx),len(names)))
    px=pd.DataFrame(100*np.exp(np.cumsum(ret,axis=0)),index=idx,columns=names)
    labels=pd.Series({name:['Information Technology','Industrials','Health Care','Financials'][i%4]
                      for i,name in enumerate(names[:27])})
    for ticker,sector in cfg['proxies'].items():labels.loc[ticker]=sector
    w,diag=allocate(px,labels,set(cfg['proxies']),px.SPY,.02,pd.Timestamp('2016-10-31'),cfg)
    assert w.sum()==pytest.approx(1,abs=1e-8)
    assert w[names[:27]].max()<=a['holding_cap']+1e-8
    assert w[['SPY','XLK','ITA']].max()<=a['proxy_cap']+1e-8
    assert w.groupby(labels).sum().max()<=a['sector_cap']+1e-8
    assert np.allclose(w.groupby(labels).sum().sort_index(),pd.Series(diag['sector_weights']).sort_index())


def test_up_to_policy_does_not_relax_infeasible_sector_caps():
    idx=pd.bdate_range('2010-01-01',periods=600)
    rng=np.random.default_rng(8)
    names=['one_stock','SPY','XLK','ITA']
    px=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(.0002,.01,(len(idx),4)),axis=0)),index=idx,columns=names)
    labels=pd.Series({'one_stock':'Information Technology',**CONFIG['proxies']})
    # Only three sleeves: 3 * 30% < 100%, so fully invested constraints must fail.
    with pytest.raises(ValueError,match='sector constraints infeasible'):
        allocate(px,labels,set(CONFIG['proxies']),px.SPY,.02,pd.Timestamp('2016-10-31'),CONFIG)


def test_optional_rank_fields_do_not_exclude_otherwise_valid_current_snapshot():
    from fundamentals import snapshot
    row=morningstar_row(1e8)
    row.FinancialStatements.BalanceSheet.OtherShortTermInvestments.HasPeriodValue=lambda p:False
    row.FinancialStatements.IncomeStatement.GrossProfit.HasPeriodValue=lambda p:False
    out=snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))
    assert np.isnan(out['short_term_investments']) and np.isnan(out['gross_profit'])
    assert out['normalized_net_income']==4e8
    assert out['equity']==1e9


def test_optional_fields_do_not_mask_API_mapping_errors():
    from fundamentals import optional_number
    with pytest.raises(RuntimeError,match='API property missing'):
        optional_number(SimpleNamespace(),'not_a_real_property','TwelveMonths')


def test_minimum_metric_rules_allow_missing_optional_profit_and_investment_factors():
    from factor_math import rank
    values={k:1. for k in CONFIG['ranking']['directions']}
    values.update(gross_profitability=np.nan,gross_margin=np.nan,net_debt_ebitda=np.nan)
    rows=[{'security_id':'A','company_id':'CA',**values},
          {'security_id':'B','company_id':'CB',**values}]
    ranked=rank(pd.DataFrame(rows).set_index('security_id'),CONFIG)
    assert set(ranked.index)=={'A','B'}


def test_component_statement_dates_and_releases_are_independently_checked():
    from fundamentals import snapshot
    row=morningstar_row(1e8)
    row.FinancialStatements.IncomeStatement.PeriodEndingDate=SimpleNamespace(
        HasPeriodValue=lambda p:True,GetPeriodValue=lambda p:pd.Timestamp('2015-12-31'))
    with pytest.raises(MissingData,match='unmatched_component_period:IncomeStatement'):
        snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))
    row=morningstar_row(1e8)
    row.FinancialStatements.CashFlowStatement.CFFileDate=SimpleNamespace(
        HasPeriodValue=lambda p:True,GetPeriodValue=lambda p:pd.Timestamp('2016-11-01'))
    with pytest.raises(MissingData,match='unavailable_component_filing:CashFlowStatement'):
        snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))


def test_vendor_quick_ratio_is_used_without_inventory_zero_imputation():
    from fundamentals import cheap_screen,snapshot
    row=morningstar_row(1e8)
    del row.FinancialStatements.BalanceSheet.Inventory
    assert cheap_screen(row,CONFIG,pd.Timestamp('2016-10-31'))
    assert snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))['quick_ratio']==1.125
    row.OperationRatios.QuickRatio.value=2.5
    assert not cheap_screen(row,CONFIG,pd.Timestamp('2016-10-31'))


def test_short_term_investments_require_complete_component_coverage():
    from fundamentals import snapshot
    row=morningstar_row(1e8)
    row.FinancialStatements.BalanceSheet.ShortTermInvestmentsAvailableForSale.value=2e7
    row.FinancialStatements.BalanceSheet.ShortTermInvestmentsTrading.value=3e7
    out=snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))
    assert out['short_term_investments']==6e7
    row.FinancialStatements.BalanceSheet.ShortTermInvestmentsHeldToMaturity.HasPeriodValue=lambda p:False
    assert np.isnan(snapshot(row,CONFIG,pd.Timestamp('2016-10-31'))['short_term_investments'])


def test_former_listing_missing_exchange_is_kept_for_historical_screen():
    obj=queued_worker();obj._formation_work=None;obj._universe_refresh=None
    obj.time=pd.Timestamp('2016-10-31');obj.next_formation=0;obj.decisions=[obj.time.date()];obj.pending=None
    row=morningstar_row(1e8);row.has_fundamental_data=True
    row.symbol=SimpleNamespace(id='TWTR_ID',value='TWTR')
    row.CompanyReference=SimpleNamespace(PrimaryExchangeID=None,CompanyId='TWTR_CO')
    row.AssetClassification=SimpleNamespace(MorningstarSectorCode=311)
    assert obj._select_at_date([row])==[row.symbol]
    assert obj._formation_work['counts']['pit_watch_reference_unusable']==1
    assert len(obj._formation_work['candidates'])==1


@pytest.mark.parametrize('key',['fundamental_period','balance_period','filing_period','annual_filing_period'])
def test_mixed_quarterly_annual_feed_config_rejected_before_run(key):
    cfg=deepcopy(CONFIG);cfg[key]='ThreeMonths'
    with pytest.raises(ValueError,match=key):
        validate_config(cfg)
