"""Estimator properties, time boundaries, strict archive, and generated QC wiring."""
import ast,copy,importlib.util,json,subprocess,sys
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]/'backtesting/quantconnect/geometry_kelly'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module

from portfolio_regime import config, estimators as model

@pytest.fixture
def cfg():return copy.deepcopy(config.CONFIG)


def test_lw_matches_sklearn_and_regularizes_singular_panel(cfg):
    from sklearn.covariance import LedoitWolf
    x=np.random.default_rng(21).normal(size=(60,5));x[:,4]=x[:,0]
    result=model.covariance(x,True)
    np.testing.assert_allclose(result,LedoitWolf().fit(x).covariance_)
    assert np.linalg.eigvalsh(result).min()>0


def test_raw_geometry_matches_previous_production_definition(cfg):
    x=np.random.default_rng(22).normal(size=(312,4))
    def score(x):return .5*np.log(np.maximum(np.linalg.eigvalsh(np.corrcoef(x.T)),cfg['eigenvalue_floor'])).mean()
    values=[score(x[i:i+60]) for i in range(253)]
    actual=model.geometry_signal(x,'geometry_raw',cfg)
    np.testing.assert_allclose(actual[:3],[values[-1],np.quantile(values[:-1],.15),np.quantile(values[:-1],.35)],atol=1e-14)
    assert actual[3] is False


def test_lw_thresholds_use_lw_not_raw(cfg):
    x=np.random.default_rng(23).normal(size=(312,4))
    result=model.geometry_signal(x,'geometry_lw',cfg)
    historical=[model.log_volume(model.correlation(model.covariance(x[i:i+60],True)),cfg['eigenvalue_floor']) for i in range(252)]
    np.testing.assert_allclose(result[1:3],np.quantile(historical,[.15,.35]))
    assert result[:3]!=model.geometry_signal(x,'geometry_raw',cfg)[:3]


def test_full_matrix_distance_detects_orientation_and_is_affine_invariant(cfg):
    a=np.diag([1.,2.,4.]);b=np.diag([4.,2.,1.])
    # Same determinant and eigenvalues, different orientations.
    assert model.log_volume(a,1e-8)==pytest.approx(model.log_volume(b,1e-8))
    assert model.riemannian_distance(a,b,1e-8)>.5
    t=np.array([[1.,.1,.2],[.1,2.,0.],[0.,.2,1.]])
    assert model.riemannian_distance(t@a@t.T,t@b@t.T,1e-8)==pytest.approx(model.riemannian_distance(a,b,1e-8))
    assert model.riemannian_distance(a,a,1e-8)==pytest.approx(0,abs=1e-14)


@pytest.mark.parametrize('method',['geometry_raw','geometry_lw','absorption','riemannian'])
def test_estimator_window_is_suffix_only_and_high_risk_direction(method,cfg):
    x=np.random.default_rng(24).normal(size=(450,4))
    result=model.geometry_signal(x,method,cfg)
    n=cfg['window']+cfg['reference_windows']+(cfg['riemannian_lag'] if method=='riemannian' else 0)
    x[:-n]=1e8
    assert result==model.geometry_signal(x,method,cfg)
    assert result[3]==(method in {'absorption','riemannian'})


def test_riemannian_reference_has_its_own_lagged_anchor(cfg):
    cfg.update(window=12,reference_windows=8,riemannian_lag=12)
    x=np.random.default_rng(25).normal(size=(32,3))
    result=model.geometry_signal(x,'riemannian',cfg)
    scores=[]
    for i in range(9):
        a=model.correlation(model.covariance(x[i:i+12],True))
        b=model.correlation(model.covariance(x[i+12:i+24],True))
        scores.append(model.riemannian_distance(a,b,cfg['eigenvalue_floor']))
    np.testing.assert_allclose(result[:3],[scores[-1],np.quantile(scores[:-1],.85),np.quantile(scores[:-1],.65)])


def test_adcc_asymmetry_stationarity_and_no_future_observations(cfg):
    rng=np.random.default_rng(26);x=rng.normal(size=(60,3))*.01
    R=model.adcc_correlation(x,cfg)
    np.testing.assert_allclose(np.diag(R),1)
    assert np.linalg.eigvalsh(R).min()>0
    # Fit only the supplied window, not any global data.
    np.testing.assert_allclose(R,model.adcc_correlation(x.copy(),cfg))


def test_adcc_thresholds_use_same_fitted_estimator(cfg):
    cfg.update(window=20,reference_windows=3)
    x=np.random.default_rng(27).normal(size=(23,3))*.01
    result=model.geometry_signal(x,'adcc_geometry',cfg)
    scores=[model.log_volume(model.adcc_correlation(x[i:i+20],cfg),cfg['eigenvalue_floor']) for i in range(4)]
    np.testing.assert_allclose(result[:3],[scores[-1],np.quantile(scores[:-1],.15),np.quantile(scores[:-1],.35)])


def test_kelly_cap_half_before_cap_and_negative_edge(cfg):
    e=np.tile([-.01,.011],126);park=np.zeros_like(e)
    full,stats=model.kelly_fraction(e,park,'kelly_full',cfg)
    half,_=model.kelly_fraction(e,park,'kelly_half',cfg)
    assert full==1 and half==1  # half of uncapped Kelly is still > 100%
    negative,_=model.kelly_fraction(-e,park,'kelly_full',cfg)
    assert negative==0
    cfg['kelly_excess_mean_retained']=.01
    full,_=model.kelly_fraction(e,park,'kelly_full',cfg)
    half,_=model.kelly_fraction(e,park,'kelly_half',cfg)
    assert 0<half<full<1 and half==pytest.approx(.5*full)
    with pytest.raises(ValueError,match='variance'):model.kelly_fraction(park,park,'kelly_full',cfg)


def test_strict_configuration(cfg):
    for name in list(cfg):
        bad=copy.deepcopy(cfg);bad.pop(name)
        with pytest.raises(ValueError,match='missing'):model.validate(bad)
    with pytest.raises(ValueError,match='unknown'):model.validate({**cfg,'typo':3})


def test_generated_project_cold_imports_and_rejects_missing_archive():
    subprocess.run([sys.executable,str(ROOT/'build.py')],check=True,capture_output=True,text=True)
    script='''
import sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])))
from overlay_config import CONFIG
from overlay_models import validate
from management import validate_experiment,MODES,ManagementController
from experiment_config import EXPERIMENT,ABLATION
from ablation import validate_ablation
from strategy_config import CONFIG as STRATEGY
from replay_selection import validate_archive
from frozen_allocations import ARCHIVE
validate(CONFIG);validate_ablation(ABLATION,EXPERIMENT)
assert len(MODES)==16
for book in ABLATION['books']:validate_experiment({**EXPERIMENT,**book})
if ARCHIVE['source_status']=='verified_dated_targets':validate_archive(ARCHIVE,STRATEGY['decision_dates'])
missing={**ARCHIVE,'source_status':'missing_archive','allocations':[]}
try:validate_archive(missing,STRATEGY['decision_dates'])
except ValueError as exc:assert 'Missing verified allocation archive' in str(exc)
else:raise AssertionError('Empty allocation archive accepted')
# Future or missing allocation records are rejected before any expensive history.
archive={'schema_version':1,'source_run_id':'test','source_status':'verified_dated_targets','decision_dates':['2016-10-31'],'allocations':[{'decision_date':'2016-10-31','known_at':'2016-11-01 00:00:00','holdings':[{'sid':'s','ticker':'s','weight':1.,'sector':'S'}]}]}
try:validate_archive(archive,['2016-10-31'])
except ValueError as exc:assert 'known_at' in str(exc)
else:raise AssertionError('Future allocation accepted')
'''
    result=subprocess.run([sys.executable,'-c',script,str(ROOT/'upload')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    main=(ROOT/'upload/main.py').read_text()
    assert 'add_universe' not in main and 'allocate(' not in main and 'history[Fundamental]' not in main
    assert 'HistoricalSelectionEngine' not in main
    for path in (ROOT/'upload').glob('*.py'):
        ast.parse(path.read_text());assert path.stat().st_size<32000


def test_sixteen_real_controllers_share_targets_and_exclude_cutoff():
    script='''
import sys
sys.path.insert(0,sys.argv[1])
from datetime import date
from types import SimpleNamespace
import numpy as np,pandas as pd
from experiment_config import EXPERIMENT,ABLATION
from overlay_config import CONFIG
from management import ManagementController,SignalDataUnavailable
from shadow_ledger import ShadowBook
from strategy_config import CONFIG as STRATEGY
# Smaller explicit statistical windows solely for this wiring test.
CONFIG.update(window=20,reference_windows=5,riemannian_lag=20,kelly_window=40)
class Sym(str):
 @property
 def id(self):return str(self)
symbols=[Sym('a'),Sym('b'),Sym('c')];market=Sym('SPY');parking=Sym('BIL')
idx=pd.bdate_range(end='2016-10-31',periods=600)
rng=np.random.default_rng(451)
prices={s:pd.Series(100*np.exp(np.cumsum(rng.normal(.0004,.01,len(idx)))),index=idx) for s in symbols+[market,parking]}
prices[parking]=pd.Series(np.exp(np.arange(len(idx))*.00003)*100,index=idx)
cutoff=date(2016,10,31);weights={s:1/3 for s in symbols}
seen=[]
def history(syms,n,day):
 seen.append(day)
 return {s:prices[s].loc[lambda p:p.index<pd.Timestamp(day)].tail(n) for s in syms}
for row in ABLATION['books']:
 ctx=SimpleNamespace(cfg=STRATEGY,market=market,pending=None,_formation_work=None,set_runtime_statistic=lambda *args:None)
 manager=ManagementController(ctx,{**EXPERIMENT,**row},history,parking,{})
 manager.sectors={s:str(s) for s in symbols}
 target=manager.annual_targets(weights,cutoff)
 assert manager.base_weights==weights and 0<=manager.scale<=1
 assert abs(sum(target.values())-1)<1e-10
 if row['risk_method'] not in {'none','kelly_full','kelly_half'}:assert manager.scale in {1.,.35}
 plan_before=dict(target)
 # A corrupted decision-session value cannot influence a rerun signal.
 for s in prices:prices[s].loc[pd.Timestamp(cutoff)]=1e50
 manager2=ManagementController(ctx,{**EXPERIMENT,**row},history,parking,{})
 manager2.sectors=manager.sectors.copy()
 assert manager2.annual_targets(weights,cutoff)==plan_before
 book=ShadowBook(row['name'],300000,STRATEGY['execution'],1000)
 marks={s:100. for s in [*symbols,parking]}
 book.rebalance(target,marks,'2016-11-01 10:00:00','annual')
 assert book.cash>=0 and book.nav(marks)<300000 and book.fees>0
 assert sum(q*100 for s,q in book.positions.items())/300000<=.98+1e-8
assert seen and all(day==cutoff for day in seen)
'''
    result=subprocess.run([sys.executable,'-c',script,str(ROOT/'upload')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_accounting_helpers_match_first_study():
    import re
    for name in ['execution.py','shadow_ledger.py','performance.py']:
        clean=lambda s:re.sub(r"RELEASE_ID\s*=\s*['\"][^'\"]+['\"]",'RELEASE_ID = VERSION',s)
        assert clean((ROOT/'upload'/name).read_text())==clean((ROOT.parent/'experiments/ablation'/name).read_text())


def test_export_reader_covers_all_sixteen_books_and_flags_missing_reviews():
    reader=load('geometry_kelly_export_reader_test',ROOT/'analyze_geometry_kelly.py')
    runtime={'Ablation status':'PARTIAL WINDOW — requested end not reached',
        'Ablation observations':'2','Research requested end':'2026-10-30',
        'Research last close':'2026-09-03','Ablation max NAV difference':'1e-9',
        'Ablation max cash difference':'1e-9',
        'Ablation missed reviews':json.dumps({code:2 if name=='geometry_lw' else 0 for name,code in reader.BOOK_CODES.items()})}
    for name in reader.NAMES:runtime[name+' metrics']=json.dumps({key:0.1 for key in reader.METRICS})
    data={'runtimeStatistics':runtime,'charts':{'Ablation NAV':{'series':{'annual_control':{'values':[[1,300000],[2,300100]]}}}}}
    rows,nav,meta=reader.analyze(data)
    assert len(rows)==16 and meta['missing_reviews_flagged']
    assert next(row for row in rows if row['name']=='geometry_lw')['missed_reviews']==2
    assert meta['actual_last_close']=='2026-09-03'
    runtime['Ablation status']='INCOMPLETE'
    with pytest.raises(ValueError,match='validated'):reader.analyze(data)


def test_delayed_archive_replays_actual_date_and_original_known_timestamp():
    script='''
import sys,types
sys.path.insert(0,sys.argv[1])
from datetime import date,datetime
from types import SimpleNamespace as NS
import replay_selection as module
archive={'schema_version':2,'source_run_id':'observed-run','source_status':'verified_dated_targets',
 'scheduled_decision_dates':['2022-10-31'],'decision_dates':['2022-11-01'],
 'allocations':[{'scheduled_decision_date':'2022-10-31','decision_date':'2022-11-01','known_at':'2022-11-01 14:28:00',
 'holdings':[{'sid':'A SID','ticker':'A','weight':1.,'sector':'Tech'}]}]}
module.validate_archive(archive,['2022-10-31'])
class Symbol:
 def __init__(self,sid,ticker):self.id=sid;self.value=ticker
fake=types.ModuleType('AlgorithmImports');fake.Symbol=Symbol;fake.SecurityIdentifier=NS(parse=lambda sid:sid)
sys.modules['AlgorithmImports']=fake
seen=[]
a=NS(cfg={'decision_dates':['2022-10-31']},decisions=[date(2022,10,31)],next_formation=0,pending=None,
 securities={},previous_benchmark=100.,log=lambda *args:None,debug=lambda *args:None,
 _ablation=NS(annual_targets=lambda weights,cutoff,sectors:seen.append(cutoff) or weights))
a._subscribe_continuation=lambda symbol:a.securities.update({symbol:object()})
module.ARCHIVE=archive;engine=module.FrozenAllocationEngine(a);engine.initialize_historical_selection()
assert a.decisions==[date(2022,11,1)]
for stamp in ['2022-10-31 15:59:00','2022-11-01 14:27:00']:
 a.time=datetime.fromisoformat(stamp);engine._advance_formation();assert not seen and a.pending is None
# Current decision-day prices remain excluded: the actual cutoff passed to the
# production annual managers is November 1, never October 31 or a future date.
a.time=datetime(2022,11,1,14,28);engine._advance_formation()
assert seen==[date(2022,11,1)] and a.formation_date==date(2022,11,1) and a.next_formation==1
bad={**archive,'source_status':'partial_dated_targets'}
try:module.validate_archive(bad,['2022-10-31'])
except ValueError:pass
else:raise AssertionError('Partial capture accepted as complete')
'''
    result=subprocess.run([sys.executable,'-c',script,str(ROOT/'upload')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
