"""Primary HRC/thematic strategy regressions; fake data cannot certify QC access."""
import ast,importlib.util,sys,json
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from copy import deepcopy
from datetime import timedelta
import numpy as np
import pandas as pd
import pytest

CLOUD=Path(__file__).parent/'hrc_strategy'
sys.path.insert(0,str(CLOUD))

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

CFG=load('_primary_hrc_config',CLOUD/'strategy_config.py').CONFIG
VALIDATE=load('_primary_hrc_validation',CLOUD/'config_validation.py').validate_config
HRC=load('_hrc_logic',CLOUD/'hrc.py')
THEME=load('_theme_logic',CLOUD/'thematic.py')


def mixin():
    tree=ast.parse((CLOUD/'selection_engine.py').read_text())
    tree.body=[n for n in tree.body if not isinstance(n,ast.ImportFrom) or n.module!='AlgorithmImports']
    ns={'Universe':SimpleNamespace(UNCHANGED='unchanged'),'Resolution':SimpleNamespace(DAILY='daily'),
        'DataNormalizationMode':SimpleNamespace(SCALED_RAW='scaled'),'Market':SimpleNamespace(USA='usa')}
    exec(compile(tree,str(CLOUD/'selection_engine.py'),'exec'),ns)
    return ns['HistoricalSelectionEngine'],ns


def test_primary_config_is_strict_and_uses_stocks_not_XLK():
    VALIDATE(deepcopy(CFG))
    assert set(CFG['proxies'])=={'SPY'}
    assert CFG['allocation']['views']==[['rel>=','Information Technology','Multi-Sector ETF',0.0]]
    assert CFG['run_mode']=='backtest'
    for action in ['missing','unknown']:
        c=deepcopy(CFG)
        if action=='missing':del c['theme']['missing_growth_percentile']
        else:c['theme']['cashrunway']=1
        with pytest.raises(ValueError,match='CONFIG.theme'):VALIDATE(c)


@pytest.mark.parametrize('formation,expected',[('2016-10-31',2016),('2017-10-31',2017),('2018-10-31',2018),
    ('2019-10-31',2019),('2020-10-30',2020),('2021-10-29',2021),('2022-10-31',2022),
    ('2023-10-31',2022),('2024-10-31',2024),('2025-10-31',2025)])
def test_every_formation_uses_available_HRC_report(formation,expected):
    r=HRC.report_at(HRC.load_archive(),formation,CFG['client']['max_report_age_days'])
    assert r['year']==expected and r['available_at']<formation


def test_revision_date_and_missing_early_report_cannot_leak():
    a=HRC.load_archive()
    assert HRC.report_at(a,'2018-09-30',800)['year']==2017
    with pytest.raises(ValueError,match='No HRC report'):HRC.report_at(a,'2015-01-01',800)


def test_HRC_name_matching_has_no_fuzzy_or_parent_promotion():
    assert HRC.normalize_name('The Procter & Gamble Company')==HRC.normalize_name('Procter & Gamble Co., The')
    assert HRC.normalize_name('Google Inc.')!=HRC.normalize_name('Alphabet Inc.')
    assert HRC.normalize_name('SAP America Inc.')!=HRC.normalize_name('SAP SE')
    assert HRC.normalize_name('Adidas North America Inc.')!=HRC.normalize_name('Adidas AG')
    names=HRC.eligibility_names(HRC.report_at(HRC.load_archive(),'2016-10-31',800))
    assert HRC.normalize_name('Microsoft Corporation') in names
    assert HRC.normalize_name('invented employer') not in names


def test_HRC_selection_does_not_require_financial_ratio_fields():
    rows=[{'security_id':'A','company_id':'A','sector':'Industrials','market_cap':2e9},
          {'security_id':'B','company_id':'B','sector':'Health Care','market_cap':1e9}]
    selected=HRC.select_clients(rows,CFG)
    assert list(selected.index)==['A','B']
    assert 'screen' not in CFG['client'] and 'min_fundamental_metrics' not in CFG['client']


def constituent(sid,when,weight=1):
    return SimpleNamespace(symbol=SimpleNamespace(id=sid),end_time=pd.Timestamp(when),weight=weight)


def test_theme_membership_uses_only_historical_buffered_snapshot():
    idx=pd.MultiIndex.from_tuples([('fund',pd.Timestamp('2016-10-20')),('fund',pd.Timestamp('2016-10-30'))])
    series=pd.Series([[constituent('old','2016-10-20')],[constituent('future','2016-10-30')]],index=idx)
    members,date=THEME.historical_members(series,pd.Timestamp('2016-10-31'),CFG['theme'])
    assert set(members)=={'old'} and date==pd.Timestamp('2016-10-20')
    with pytest.raises(RuntimeError,match='Stale'):THEME.historical_members(series,pd.Timestamp('2017-01-01'),CFG['theme'])
    with pytest.raises(RuntimeError,match='No historical ETF constituent data'):THEME.historical_members(series.iloc[:0],pd.Timestamp('2016-10-31'),CFG['theme'])


def test_theme_stock_can_have_negative_earnings_and_FCF():
    from test_strategy import morningstar_row,set_period_metadata
    row=set_period_metadata(morningstar_row(1e8),'2016-06-30','2015-12-31')
    del row.FinancialStatements.IncomeStatement.NormalizedIncome
    del row.OperationRatios
    row.FinancialStatements.CashFlowStatement.OperatingCashFlow.value=-1e7
    out=THEME.theme_snapshot(row,CFG,pd.Timestamp('2016-10-31'))
    assert out['period_end']==pd.Timestamp('2015-12-31')
    row.FinancialStatements.BalanceSheet.CashAndCashEquivalents.value=1e6
    from fundamentals import MissingData
    assert THEME.theme_snapshot(row,CFG,pd.Timestamp('2016-10-31'))['market_cap']==6e9


def test_theme_selection_is_not_a_present_day_winner_list():
    cfg=deepcopy(CFG);cfg['theme']['themes']={'chips':{'etfs':['XSD'],'top_n':2}}
    rows=[{'security_id':n,'company_id':n,'sector':'Information Technology','market_cap':cap,
           'revenue_growth':growth,'momentum':mom,'themes':['chips']} for n,cap,growth,mom in
          [('old-small-loser',1e9,.1,-.3),('old-small-growth',2e9,.5,.2),('old-mid-growth',3e9,.3,.1),('megacap',100e9,1.,1.)]]
    selected,diag=THEME.select_themes(rows,cfg)
    assert set(selected.index)=={'old-small-growth','old-mid-growth'}
    assert diag['chips']['selected']==2


def test_first_membership_failure_happens_in_initialization_before_screening():
    cls,ns=mixin();obj=SimpleNamespace(cfg=deepcopy(CFG));engine=cls(obj)
    obj.decisions=[pd.Timestamp(d).date() for d in CFG['decision_dates']]
    obj.log=lambda s:None;obj.universe_settings=object()
    obj.universe=SimpleNamespace(etf=lambda *a:object());obj.add_universe=lambda u:u
    obj.history=lambda *a,**k:pd.Series(dtype=object)
    with pytest.raises(RuntimeError,match='No historical ETF constituent data'):engine.initialize_historical_selection()


def test_theme_API_checks_complete_during_initialization_and_cache_cutoff():
    cls,ns=mixin();obj=SimpleNamespace(cfg=deepcopy(CFG));engine=cls(obj)
    obj.decisions=[pd.Timestamp(d).date() for d in CFG['decision_dates']]
    logs=[];obj.log=logs.append;obj.universe_settings=object()
    obj.universe=SimpleNamespace(etf=lambda ticker,*a:ticker);obj.add_universe=lambda u:u
    queries=[]
    def history(universe,start,end,resolution,**kwargs):
        assert kwargs=={'flatten':False}
        queries.append((universe,start,end))
        assert start<pd.Timestamp('2016-10-31') and end==pd.Timestamp('2016-10-23')
        idx=pd.MultiIndex.from_tuples([(universe,pd.Timestamp('2016-10-20'))])
        return pd.Series([[constituent(universe+'-stock','2016-10-20')]],index=idx)
    obj.history=history;engine.initialize_historical_selection()
    assert len(queries)==6
    assert any('THEME_DATA_PREFLIGHT_COMPLETE' in line for line in logs)
    assert len(engine._theme_memberships(pd.Timestamp('2016-10-31')))==6
    assert len(queries)==6


def test_primary_upload_files_are_syntax_valid_and_under_cloud_limit():
    files=list(CLOUD.glob('*.py'));assert len(files)==23
    for p in files:
        assert p.stat().st_size<32000,p.name
        ast.parse(p.read_text())


def test_selection_unions_roles_and_counts_overlapping_companies_once():
    cls,ns=mixin();obj=SimpleNamespace(cfg=deepcopy(CFG));engine=cls(obj)
    logs=[];obj.debug=logs.append;obj.log=logs.append
    obj.proxy_symbols={'SPY':'SPY_SYMBOL'};obj.next_formation=0
    sectors=list(CFG['sector_codes'].values());factor=[];client=[];theme=[];symbols={}
    def rec(sid,company,i):
        symbols[sid]=sid+'_SYMBOL'
        return {'security_id':sid,'company_id':company,'sector':sectors[i%len(sectors)],'market_cap':(i+1)*1e9,
                **{name:float(i+1) for name in CFG['ranking']['directions']}}
    for i in range(40):factor.append(rec('F'+str(i),'COMP'+str(i),i))
    for i in range(9):client.append(rec('C'+str(i),'COMP0' if i==0 else 'CLIENT'+str(i),i+40))
    for j,(name,spec) in enumerate(CFG['theme']['themes'].items()):
        for i in range(spec['top_n']):
            sid='T'+name+str(i);r=rec(sid,'COMP1' if j==0 and i==0 else sid,49+j)
            r.update(themes=[name],market_cap=(i+1)*1e9,revenue_growth=.2+i*.1,momentum=.1+i*.1);theme.append(r)
    idx=pd.bdate_range('2006-10-30','2016-10-28');rng=np.random.default_rng(4)
    prices={sid:pd.Series(100*np.exp(np.cumsum(rng.normal(.0002,.01,len(idx)))),index=idx) for sid in symbols}
    prices.update({t:pd.Series(100.,index=idx) for t in CFG['proxies']})
    work={'counts':Counter(),'rows':factor,'client_rows':client,'theme_rows':theme,'prices':prices,
          'defense_rows':[{'security_id':'F35','company_id':'COMP35','sector':sectors[35%len(sectors)],'market_cap':50e9,'market_beta':.5},
                          {'security_id':'F36','company_id':'COMP36','sector':sectors[36%len(sectors)],'market_cap':40e9,'market_beta':.6}],
          'symbols':symbols,'market':prices['SPY'],'rf':.02,'cutoff':pd.Timestamp('2016-10-31')}
    captured={}
    def allocator(panel,labels,proxy_names,market,rf,cutoff,cfg):
        captured['panel']=panel;captured['labels']=labels
        assert set(proxy_names)=={'SPY'} and len(panel.columns)==59
        return pd.Series(1/len(labels),index=labels.index),{}
    ns['allocate']=allocator;engine._finish_formation(work)
    assert obj.next_formation==1 and len(obj.pending)==59
    assert 'C0_SYMBOL' not in obj.pending and 'Tchips0_SYMBOL' not in obj.pending
    assert len(obj.pending_role_ids['client'])==9 and len(obj.pending_role_ids['theme'])==11
    assert any('"unique_companies": 58' in line for line in logs)
    assert obj._formation_work is None


def test_theme_price_cutoff_and_growth_are_measured_from_old_reports():
    from test_strategy import morningstar_row,set_period_metadata
    records=[]
    for year,revenue in [(2014,1e9),(2015,1.4e9)]:
        row=set_period_metadata(morningstar_row(1e8),'2016-06-30',str(year)+'-12-31')
        row.FinancialStatements.FileDate.values['TwelveMonths']=pd.Timestamp(f'{year+1}-02-15')
        row.FinancialStatements.IncomeStatement.TotalRevenue.value=revenue
        row.EndTime=pd.Timestamp(f'{year+1}-02-16');records.append(row)
    idx=pd.bdate_range('2010-01-01','2016-10-28');prices=pd.Series(np.linspace(10,30,len(idx)),index=idx)
    current={'period_end':pd.Timestamp('2015-12-31'),'revenue':1.4e9,'market_cap':1e9}
    result=THEME.theme_features(current,records,prices,prices,pd.Timestamp('2016-10-31'),CFG)
    assert result['revenue_growth']==pytest.approx(.4)
    future=pd.concat([prices,pd.Series([31.],index=[pd.Timestamp('2016-10-31')])])
    with pytest.raises(ValueError,match='future'):THEME.theme_features(current,records,future,future,pd.Timestamp('2016-10-31'),CFG)


def test_missing_theme_growth_gets_configured_neutral_rank_not_exclusion():
    cfg=deepcopy(CFG);cfg['theme']['themes']={'cloud':{'etfs':['SKYY'],'top_n':2}}
    rows=[{'security_id':str(i),'company_id':str(i),'sector':'Information Technology','market_cap':1e9,
           'themes':['cloud'],'revenue_growth':np.nan,'momentum':i*.1} for i in range(2)]
    selected,diag=THEME.select_themes(rows,cfg)
    assert len(selected)==2 and np.isfinite(selected.theme_score).all()


def test_defense_is_large_low_beta_selection_and_not_an_ETF_holding():
    rows=[{'security_id':n,'company_id':n,'sector':'Industrials','market_cap':cap,'market_beta':beta}
          for n,cap,beta in [('large-high-beta',90e9,1.4),('large-low-beta',60e9,.6),('other-low-beta',50e9,.7),('mid',10e9,.9)]]
    selected=THEME.select_defense(rows,CFG)
    assert list(selected.index)==['large-low-beta','other-low-beta']
    assert 'ITA' not in CFG['proxies'] and CFG['defense']['etfs']==['ITA']


def test_theme_with_missing_statements_still_enters_stock_selection():
    from test_strategy import morningstar_row
    row=morningstar_row(1e8)
    row.FinancialStatements.PeriodEndingDate.HasPeriodValue=lambda period:False
    current=THEME.theme_snapshot(row,CFG,pd.Timestamp('2016-10-31'))
    assert np.isnan(current['revenue']) and current['period_end'] is None
    idx=pd.bdate_range('2010-01-01','2016-10-28');prices=pd.Series(np.linspace(10,30,len(idx)),index=idx)
    values=THEME.theme_features(current,[],prices,prices,pd.Timestamp('2016-10-31'),CFG)
    assert np.isnan(values['revenue_growth']) and np.isfinite(values['momentum'])


def test_missing_factor_financial_data_cannot_exclude_an_HRC_or_defense_candidate():
    from test_strategy import morningstar_row,set_period_metadata
    cls,ns=mixin();obj=SimpleNamespace(cfg=deepcopy(CFG));engine=cls(obj);obj.hrc_archive=HRC.load_archive()
    obj._universe_refresh=None;obj._formation_work=None;obj.next_formation=0;obj.pending=None
    obj.time=pd.Timestamp('2016-10-31');obj.decisions=[obj.time.date()]
    obj.log=lambda s:None;obj.debug=lambda s:None;obj._work_minutes_before_deadline=lambda:388
    engine._theme_memberships=lambda cutoff:{'MSFT_ID':{'defense'}}
    engine._check_role_candidates=lambda candidates:None
    row=set_period_metadata(morningstar_row(1e8),'2016-06-30','2015-12-31')
    row.FinancialStatements.IncomeStatement.NormalizedIncome.HasPeriodValue=lambda p:False
    row.has_fundamental_data=True;row.symbol=SimpleNamespace(id='MSFT_ID',value='FAKE')
    row.CompanyReference=SimpleNamespace(PrimaryExchangeID=None,CompanyId='ISSUER',StandardName='Microsoft Corp')
    row.AssetClassification=SimpleNamespace(MorningstarSectorCode=311)
    selected=engine._select_at_date([row]);candidate=obj._formation_work['candidates'][0]
    assert selected==[row.symbol]
    assert not candidate['factor_enabled'] and candidate['client_enabled'] and candidate['defense_enabled']


def test_missing_HRC_identity_coverage_fails_before_history_work():
    cls,ns=mixin();obj=SimpleNamespace(cfg=deepcopy(CFG));engine=cls(obj)
    candidates=[{'factor_enabled':True,'client_enabled':False,'defense_enabled':True,'theme_current':{},'themes':list(CFG['theme']['themes'])}]
    with pytest.raises(RuntimeError,match='HRC issuer-name/size matches before historical'):engine._check_role_candidates(candidates)


def test_upload_sources_have_no_compression_or_binary_payload_loader():
    forbidden={'zlib','base64','gzip','bz2','lzma','marshal','pickle'}
    for path in CLOUD.glob('*.py'):
        tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert not {n.name.split('.')[0] for n in node.names}&forbidden,path.name
            if isinstance(node,ast.ImportFrom):
                assert node.module.split('.')[0] not in forbidden,path.name
        assert 'ARCHIVE_B64' not in path.read_text(),path.name


def test_plaintext_reports_preserve_every_reviewed_employer_and_date():
    original=json.loads((Path(__file__).parents[1]/'hrc/archive.json').read_text())
    actual=HRC.load_archive()
    assert original['schema_version']==actual['schema_version']
    assert original['vintage_policy']==actual['vintage_policy']
    assert len(original['reports'])==len(actual['reports'])==9
    for source,report in zip(original['reports'],actual['reports']):
        assert list(source['employers'])==report['employers']
        assert {k:v for k,v in source.items() if k!='employers'}=={k:v for k,v in report.items() if k!='employers'}


def test_managed_base_is_single_and_composed_callbacks_share_algorithm_state():
    """Reproduce the rejected class shape, then exercise real initialize/on_data wiring."""
    tree=ast.parse((CLOUD/'main.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    assert len(node.bases)==1 and isinstance(node.bases[0],ast.Name) and node.bases[0].id=='QCAlgorithm'
    class ManagedMeta(type):
        def __new__(meta,name,bases,namespace):
            if len(bases)>1 and any(isinstance(base,ManagedMeta) for base in bases):
                raise TypeError('cannot use multiple inheritance with managed classes')
            return super().__new__(meta,name,bases,namespace)
    class FakeQC(metaclass=ManagedMeta):
        def __init__(self):
            self.live_mode=False;self.settings=SimpleNamespace();self.universe_settings=SimpleNamespace()
            self.logs=[];self.callbacks=[];self.time=pd.Timestamp('1998-01-01')
        def log(self,message):self.logs.append(message)
        debug=log
        def set_start_date(self,y,m,d):self.time=pd.Timestamp(year=y,month=m,day=d)
        def set_end_date(self,y,m,d):self.end=(y,m,d)
        def set_time_zone(self,zone):self.zone=zone
        def set_cash(self,amount):self.cash_amount=amount
        def set_brokerage_model(self,*args):pass
        def set_risk_free_interest_rate_model(self,model):self.risk_free_interest_rate_model=model
        def add_security_initializer(self,callback):self.security_callback=callback
        def add_equity(self,ticker,*args,**kwargs):return SimpleNamespace(symbol=ticker+'_SYMBOL')
        def set_benchmark(self,symbol):self.benchmark_symbol=symbol
        def add_universe(self,callback):self.callbacks.append(callback)
    with pytest.raises(TypeError,match='multiple inheritance'):
        ManagedMeta('RejectedShape',(type('Mixin',(),{}),FakeQC),{})
    cls,helper_ns=mixin()
    class ProbeEngine(cls):
        def initialize_historical_selection(self):self.algorithm.selection_initialized=True
        def _advance_formation(self):
            self.algorithm.advance_calls+=1
            return super()._advance_formation()
    from datetime import date
    from portfolio import validate_allocator_runtime
    from inspect import signature
    namespace={'IdentityBridgeController':lambda *args:SimpleNamespace(advance=lambda data:None), 'RELEASE_ID':'2026-11-30-identity-bridge2',
        'importlib':SimpleNamespace(import_module=lambda name:SimpleNamespace(__name__=name,RELEASE_ID='2026-11-30-identity-bridge2')),
        'validate_release_modules':load('_release_exec',CLOUD/'execution.py').validate_release_modules,
        'signature':signature,'summarize':load('_startup_performance',CLOUD/'performance.py').summarize,'QCAlgorithm':FakeQC,'CONFIG':deepcopy(CFG),'validate_config':VALIDATE,
        'SymbolPropertiesDatabase':SimpleNamespace(from_data_folder=lambda:object()),
        'SymbolProperties':object,'SecurityType':SimpleNamespace(EQUITY='equity'),
        'Market':SimpleNamespace(USA='usa'),'configure_equity_lot_size':lambda *args:None,
        'observe_market_data':load('_observed_exec',CLOUD/'execution.py').observe_market_data,
        'SplitType':SimpleNamespace(SPLIT_OCCURRED='split'),
        'HistoricalSelectionEngine':ProbeEngine,'validate_allocator_runtime':validate_allocator_runtime,
        'date':date,'json':json,'pd':pd,'np':np,
        'BrokerageName':SimpleNamespace(QUANT_CONNECT_BROKERAGE='qc'),
        'AccountType':SimpleNamespace(MARGIN='margin'),'InterestRateProvider':lambda:object(),
        'Resolution':SimpleNamespace(HOUR='hour',MINUTE='minute'),
        'DataNormalizationMode':SimpleNamespace(RAW='raw')}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'primary_managed_shape','exec'),namespace)
    algorithm=namespace['GlanceHistoricalStrategy']();algorithm.initialize()
    assert algorithm.selection_initialized and algorithm.replay_initialized
    assert algorithm._selection.algorithm is algorithm
    assert algorithm.callbacks[0].__self__ is algorithm._selection
    assert algorithm.callbacks[0].__name__=='_select'
    algorithm.advance_calls=0;algorithm.time=pd.Timestamp('2016-10-31 09:31')
    algorithm._close_for_day=lambda:pd.Timestamp('2016-10-31 16:00')
    algorithm.on_data(SimpleNamespace(delistings={},splits={},dividends={},bars={algorithm.clock:SimpleNamespace(end_time=algorithm.time,close=100.)}))
    assert algorithm.advance_calls==1 and algorithm.replay_failure is None


def test_shared_recent_window_rejects_individually_well_covered_but_gapped_candidate():
    cls,ns=mixin()
    idx=pd.bdate_range('2014-01-01',periods=650)
    cutoff=idx[-1]+pd.Timedelta(days=1)
    market=pd.Series(np.linspace(100,150,len(idx)),index=idx)
    complete=market*2;gapped=complete.copy();gapped.iloc[-40]=np.nan
    # Both would pass a standalone 95%-of-600 availability rule.
    assert gapped.tail(600).notna().mean()>.95
    prices={'SPY':market,'complete':complete,'gapped':gapped}
    obj=SimpleNamespace(cfg=deepcopy(CFG),proxy_symbols={'SPY':'spy'},
        _price_histories=lambda *args:prices,price_history_rejections={},previous_benchmark=None,
        risk_free_interest_rate_model=SimpleNamespace(get_interest_rate=lambda when:.02),debug=lambda message:None)
    engine=cls(obj);checked=[]
    engine._check_role_candidates=lambda candidates:checked.append(candidates)
    engine._check_theme_company_capacity=lambda candidates:None
    work={'symbols':{'complete':'c','gapped':'g'},'start':idx[0],'cutoff':cutoff,
          'candidates':[{'sid':sid,'factor_enabled':True,'client_enabled':False,'defense_enabled':False,'theme_current':None} for sid in ['complete','gapped']],'counts':Counter()}
    engine._prepare_formation_prices(work)
    assert [c['sid'] for c in work['candidates']]==['complete']
    assert checked==[work['candidates']]
    assert work['counts']['incomplete_shared_recent_price_window']==1


def test_worker_adapts_to_large_pool_and_keeps_same_day_deadline():
    cls,ns=mixin();cfg=deepcopy(CFG)
    time=pd.Timestamp('2016-10-31 09:31')
    obj=SimpleNamespace(cfg=cfg,time=time,formation_date=time.date(),_last_work_time=None,
        _close_for_day=lambda:pd.Timestamp('2016-10-31 16:00'),debug=lambda message:None)
    work={'phase':'candidates','candidates':list(range(1200)),'cursor':0,'rows':[],
          'cutoff':pd.Timestamp('2016-10-31')}
    obj._formation_work=work;engine=cls(obj);processed=[]
    engine._process_candidate=lambda work,candidate:processed.append(candidate)
    engine._advance_formation()
    assert len(processed)==4 and work['cursor']==4
    obj.time=pd.Timestamp('2016-10-31 15:59')
    with pytest.raises(RuntimeError,match='deadline'):engine._advance_formation()


def test_primary_joint_solver_retries_same_constraints_and_rejects_failed_feasible_solution(monkeypatch):
    module=load('_primary_portfolio_retry',CLOUD/'portfolio.py')
    names=['a','b','c','d'];mu=pd.Series([.03,.02,.04,.01],index=names)
    cov=pd.DataFrame(np.eye(4)*.04,index=names,columns=names)
    labels=pd.Series(['A','A','B','B'],index=names)
    budgets=pd.Series({'A':.5,'B':.5});limits=pd.Series(.4,index=names);floors=pd.Series(.01,index=names)
    original=module.minimize;calls=[]
    def once_failed(fun,x0,**kwargs):
        calls.append(x0.copy())
        if len(calls)==1:return SimpleNamespace(success=False,x=x0.copy(),message='synthetic mode 8')
        return original(fun,x0,**kwargs)
    monkeypatch.setattr(module,'minimize',once_failed)
    w=module.joint_allocation(mu,cov,labels,budgets,limits,floors,CFG['allocation']['optimizer'])
    assert w.attrs['optimizer_attempts']==2
    assert np.allclose(w.groupby(labels).sum(),budgets)
    assert not np.array_equal(calls[0],calls[1])
    monkeypatch.setattr(module,'minimize',lambda fun,x0,**kwargs:SimpleNamespace(success=False,x=x0,message='failed feasible'))
    with pytest.raises(RuntimeError,match='deterministic retries'):
        module.joint_allocation(mu,cov,labels,budgets,limits,floors,CFG['allocation']['optimizer'])


def test_closing_slice_cannot_submit_market_on_open_order():
    tree=ast.parse((CLOUD/'main.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_execute_pending')
    namespace={}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'close_guard','exec'),namespace)
    now=pd.Timestamp('2016-11-01 16:00')
    obj=SimpleNamespace(pending={'name':1.},time=now,formation_date=pd.Timestamp('2016-10-31').date(),
        _close_for_day=lambda:now)
    namespace['_execute_pending'](obj,SimpleNamespace())
    assert obj.pending=={'name':1.}


@pytest.mark.parametrize('group,expected',[(31120,{'hardware'}),(31110,set()),(None,set())])
def test_broad_technology_membership_cannot_admit_nonhardware_company(group,expected):
    from test_strategy import morningstar_row,set_period_metadata
    cls,ns=mixin();obj=SimpleNamespace(cfg=deepcopy(CFG));engine=cls(obj)
    obj.hrc_archive=HRC.load_archive();obj._universe_refresh=None;obj._formation_work=None
    obj.next_formation=0;obj.pending=None;obj.time=pd.Timestamp('2016-10-31');obj.decisions=[obj.time.date()]
    obj.log=lambda s:None;obj.debug=lambda s:None;obj._work_minutes_before_deadline=lambda:388
    engine._theme_memberships=lambda cutoff:{'TEST_ID':{'hardware'}}
    engine._check_role_candidates=lambda candidates:None
    row=set_period_metadata(morningstar_row(1e8),'2016-06-30','2015-12-31')
    row.has_fundamental_data=True;row.symbol=SimpleNamespace(id='TEST_ID',value='FAKE')
    row.CompanyReference=SimpleNamespace(PrimaryExchangeID=None,CompanyId='ISSUER',StandardName='Microsoft Corp')
    row.AssetClassification=SimpleNamespace(MorningstarSectorCode=311,MorningstarIndustryGroupCode=group)
    engine._select_at_date([row])
    candidate=obj._formation_work['candidates'][0]
    assert set(candidate['themes'])==expected
    assert CFG['theme']['themes']['hardware']['etfs']==['IYW']
    assert CFG['theme']['industry_group_filters']=={'hardware':[31120]}


def test_empty_frame_is_reported_as_missing_coverage_not_binding_error():
    with pytest.raises(RuntimeError,match='No historical ETF constituent data.*empty DataFrame'):
        THEME.historical_members(pd.DataFrame(),pd.Timestamp('2016-10-31'),CFG['theme'])


@pytest.mark.parametrize('reverse',[False,True])
def test_later_empty_snapshot_cannot_erase_usable_SKYY_membership(reverse):
    dates=['2019-09-25','2019-10-21','2019-10-22']
    snapshots=[[constituent('valid','2019-09-25')],[],[constituent('zero','2019-10-22',0),constituent('nan','2019-10-22',float('nan'))]]
    history=pd.Series(snapshots,index=pd.MultiIndex.from_tuples([('SKYY',pd.Timestamp(d)) for d in dates]))
    if reverse:history=history.iloc[::-1]
    members,when=THEME.historical_members(history,pd.Timestamp('2019-10-31'),CFG['theme'])
    assert set(members)=={'valid'} and when==pd.Timestamp('2019-09-25')
    assert (pd.Timestamp('2019-10-31')-when).days==36


def test_empty_later_rows_never_bypass_membership_age_or_publication_limits():
    history=pd.Series([[constituent('too-old','2019-08-01')],[]],
        index=pd.MultiIndex.from_tuples([('SKYY',pd.Timestamp('2019-08-01')),('SKYY',pd.Timestamp('2019-10-22'))]))
    with pytest.raises(RuntimeError,match='Stale'):
        THEME.historical_members(history,pd.Timestamp('2019-10-31'),CFG['theme'])
    empty=pd.Series([[],[]],index=pd.MultiIndex.from_tuples([('SKYY',pd.Timestamp('2019-10-21')),('SKYY',pd.Timestamp('2019-10-22'))]))
    with pytest.raises(RuntimeError,match='No dated'):
        THEME.historical_members(empty,pd.Timestamp('2019-10-31'),CFG['theme'])



def test_actual_formation_membership_handles_empty_snapshots_across_all_six_sources():
    cls,ns=mixin();cfg=deepcopy(CFG);cutoff=pd.Timestamp('2019-10-31')
    tickers={ticker for spec in list(cfg['theme']['themes'].values())+[cfg['defense']] for ticker in spec['etfs']}
    calls=[];logs=[]
    def history(universe,start,end,resolution,**kwargs):
        assert kwargs=={'flatten':False}
        calls.append(universe)
        assert pd.Timestamp(end)==pd.Timestamp('2019-10-23')
        index=pd.MultiIndex.from_tuples([(universe,pd.Timestamp(d)) for d in ['2019-09-25','2019-10-21','2019-10-22']])
        return pd.Series([[constituent(universe+'-member','2019-09-25')],[],[]],index=index)
    owner=SimpleNamespace(cfg=cfg,theme_cache={},theme_universes={t:t for t in tickers},history=history,log=logs.append)
    engine=cls(owner);members=engine._theme_memberships(cutoff)
    assert len(calls)==len(tickers)==6 and len(members)==6
    assert members['SKYY-member']=={'cloud'} and members['ITA-member']=={'defense'}
    assert engine._theme_memberships(cutoff)==members and len(calls)==6
    assert len(logs)==6 and all('2019-09-25' in line for line in logs)


def test_random_snapshot_order_and_empty_rows_do_not_change_latest_usable_membership():
    rng=np.random.default_rng(701);cutoff=pd.Timestamp('2019-10-31');safe_end=cutoff-pd.Timedelta(days=8)
    for trial in range(150):
        days=rng.choice(np.arange(9,61),size=12,replace=False)
        candidates=[];rows=[];index=[]
        for i,age in enumerate(days):
            when=cutoff-pd.Timedelta(days=int(age));sid=f'{trial}-{i}'
            usable=bool(rng.integers(0,2))
            snapshot=[constituent(sid,when,1)] if usable else ([] if i%2 else [constituent(sid,when,0)])
            rows.append(snapshot);index.append(('SKYY',when))
            if usable:candidates.append((when,sid))
        history=pd.Series(rows,index=pd.MultiIndex.from_tuples(index)).iloc[rng.permutation(len(rows))]
        if not candidates:
            with pytest.raises(RuntimeError,match='No dated'):THEME.historical_members(history,cutoff,CFG['theme'])
        else:
            latest,sid=max(candidates)
            if (cutoff-latest).days>CFG['theme']['maximum_snapshot_age_days']:
                with pytest.raises(RuntimeError,match='Stale'):THEME.historical_members(history,cutoff,CFG['theme'])
            else:
                members,when=THEME.historical_members(history,cutoff,CFG['theme'])
                assert when==latest and when<safe_end and set(members)=={sid}


@pytest.mark.parametrize('reverse',[False,True])
def test_conflicting_same_date_memberships_fail_early_in_either_order(reverse):
    idx=pd.MultiIndex.from_tuples([('SKYY',pd.Timestamp('2019-09-25'))]*2)
    snapshots=pd.Series([[constituent('A','2019-09-25')],[constituent('B','2019-09-25')]],index=idx)
    if reverse:snapshots=snapshots.iloc[::-1]
    with pytest.raises(RuntimeError,match='Conflicting same-date ETF'):
        THEME.historical_members(snapshots,pd.Timestamp('2019-10-31'),CFG['theme'])


def test_young_theme_company_fails_role_precheck_before_fundamental_requests():
    cls,ns=mixin();cfg=deepcopy(CFG);idx=pd.bdate_range('2014-01-01',periods=650)
    cutoff=idx[-1]+pd.Timedelta(days=1);rng=np.random.default_rng(9)
    market=pd.Series(100*np.exp(np.cumsum(rng.normal(.0002,.01,len(idx)))),index=idx)
    prices={'SPY':market,'old':market*2,'young':market.iloc[-520:]*3}
    candidates=[{'sid':'old','company':'old','factor_enabled':True,'client_enabled':True,'defense_enabled':True,
                 'theme_current':{},'themes':[name for name in cfg['theme']['themes'] if name!='cloud']},
                {'sid':'young','company':'young','factor_enabled':False,'client_enabled':False,'defense_enabled':False,
                 'theme_current':{},'themes':['cloud']}]
    calls=[]
    owner=SimpleNamespace(cfg=cfg,proxy_symbols={'SPY':'SPY'},_price_histories=lambda *args:prices,
        price_history_rejections={},debug=lambda s:None,log=lambda s:None,history=lambda *args:calls.append(args))
    engine=cls(owner)
    work={'symbols':{'old':'old','young':'young'},'start':idx[0],'cutoff':cutoff,'candidates':candidates,'counts':Counter(),'phase':'prices'}
    with pytest.raises(RuntimeError,match='Insufficient historical cloud candidates before screening'):
        engine._prepare_formation_prices(work)
    assert work['phase']=='prices' and not calls
    assert work['counts']['price_precheck:theme:insufficient_discretionary_price_history']==1


def test_theme_minimums_require_a_feasible_distinct_company_assignment():
    cls,ns=mixin();owner=SimpleNamespace(cfg=deepcopy(CFG),log=lambda s:None);engine=cls(owner)
    candidates=[{'company':('shared' if name in ['chips','cloud'] else name),'theme_current':{},'themes':[name]}
                for name in CFG['theme']['themes']]
    with pytest.raises(RuntimeError,match='Insufficient distinct thematic companies'):
        engine._check_theme_company_capacity(candidates)
    candidates.append({'company':'chip_alternative','theme_current':{},'themes':['chips']})
    engine._check_theme_company_capacity(candidates)


@pytest.mark.parametrize('bad_value,reason',[(0.,'nonpositive'),(float('nan'),'nonfinite')])
def test_price_history_rejections_name_actual_cause_instead_of_recent_window(bad_value,reason):
    tree=ast.parse((CLOUD/'main.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlanceHistoricalStrategy')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_price_histories')
    ns={'np':np,'pd':pd,'MissingData':ValueError,'Resolution':SimpleNamespace(DAILY='daily')}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'price_rejection_method','exec'),ns)
    idx=pd.MultiIndex.from_tuples([(s,pd.Timestamp(d)) for s in ['BAD','GOOD'] for d in ['2019-10-29','2019-10-30']])
    frame=pd.DataFrame({'close':[100.,bad_value,100.,101.]},index=idx)
    owner=SimpleNamespace(history=lambda *args,**kwargs:frame)
    result=ns['_price_histories'](owner,{'bad':'BAD','good':'GOOD'},pd.Timestamp('2019-10-01'),pd.Timestamp('2019-10-31'),'scaled')
    assert set(result)=={'good'} and owner.price_history_rejections=={reason:1}
