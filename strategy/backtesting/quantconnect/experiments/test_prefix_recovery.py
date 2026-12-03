"""Recovered targets are replayed at their original timestamps without screening."""
import copy,hashlib,importlib.util,json,sys,ast,subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
spec=importlib.util.spec_from_file_location('tested_prefix_replay',ROOT/'prefix_replay.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class SID(str):
    @property
    def symbol(self):return self.split(' ')[0]
class Symbol:
    def __init__(self,sid,label):self.id=SID(sid);self.value=label
    def __hash__(self):return hash(self.id)
    def __eq__(self,other):return isinstance(other,Symbol) and self.id==other.id
    def __str__(self):return self.value


def prefix():
    schedule=['2016-10-31','2017-10-31','2018-10-31'];rows=[]
    for day in schedule[:2]:
        rows.append({'decision_date':day,'known_at':day+' 12:47:00','holdings':[
            {'sid':'OLD SID','ticker':'OLD SID','weight':.7,'sector':'Tech'},
            {'sid':'SPY SID','ticker':'SPY','weight':.3,'sector':'Broad Equity (ETF)'}]})
    archive={'schema_version':1,'source_run_id':'original-run','source_status':'partial_dated_targets','decision_dates':schedule,'allocations':rows}
    return {'archive':archive,'payload_sha256':hashlib.sha256(m.canonical(archive).encode()).hexdigest()},schedule


@pytest.fixture
def environment(monkeypatch):
    fake=NS(Symbol=Symbol,SecurityIdentifier=NS(parse=SID),Universe=NS(UNCHANGED='UNCHANGED'))
    monkeypatch.setitem(sys.modules,'AlgorithmImports',fake)
    p,schedule=prefix();seen=[];market=Symbol('SPY SID','SPY');runtime={}
    a=NS(cfg={'decision_dates':schedule},next_formation=0,time=datetime(2016,10,31,9,31),pending=None,
        _formation_work=None,_universe_refresh=None,securities={market:object()},market=market,
        proxy_symbols={'SPY':market},previous_benchmark=100.,log=lambda *args:None,debug=lambda *args:None,
        set_runtime_statistic=lambda k,v:runtime.update({k:v}),
        _ablation=NS(annual_targets=lambda w,d,s:seen.append((dict(w),d,dict(s))) or dict(w)))
    a._subscribe_continuation=lambda s:a.securities.update({s:object()})
    return m.PrefixReplay(a,p),a,seen,p,runtime


def test_prefix_waits_for_original_timestamp_preserves_targets_and_hands_off(environment):
    helper,a,seen,p,runtime=environment
    original=copy.deepcopy(p)
    selected=helper.select();assert len(selected)==2 and a._formation_work['phase']=='recovered_prefix'
    a.time=datetime(2016,10,31,12,46);assert helper.advance() and not seen
    a.time=datetime(2016,10,31,12,47);assert helper.advance()
    assert len(seen)==1 and str(seen[0][1])=='2016-10-31' and a.next_formation==1
    assert {str(s.id):w for s,w in a.pending.items()}=={'OLD SID':.7,'SPY SID':.3}
    assert next(s.value for s in a.pending if str(s.id)=='OLD SID')=='OLD'
    assert p==original
    assert a._formation_work is None and helper.reused==1
    a.pending=None
    assert len(helper.select())==1
    a.time=datetime(2017,10,30,16);assert helper.select()=='UNCHANGED' and helper.advance() and len(seen)==1
    a.time=datetime(2017,10,31,12,47);assert helper.advance()
    assert helper.reused==2 and a.next_formation==2 and not helper.owns_next_slot()
    assert helper.advance() is False


def test_prefix_cannot_publish_late_or_before_known_at(environment):
    helper,a,seen,p,_=environment
    a.time=datetime(2016,10,30,16);assert helper.advance() and not seen
    a.time=datetime(2016,11,1,9,31)
    with pytest.raises(RuntimeError,match='Missed actual'):helper.advance()


def test_prefix_cannot_cross_session_or_overwrite_pending_annual_orders(environment):
    helper,a,seen,p,_=environment
    a.pending={a.market:1.}
    with pytest.raises(RuntimeError,match='Prior native'):helper.advance()
    a.pending=None;helper.select();a.time=datetime(2016,11,1,9,31)
    with pytest.raises(RuntimeError,match='spilled'):helper.advance()


def test_prefix_checksum_schedule_order_and_identity_are_strict():
    p,schedule=prefix()
    bad=copy.deepcopy(p);bad['archive']['allocations'][0]['holdings'][0]['weight']=.5
    with pytest.raises(ValueError,match='checksum'):m.validate_prefix(bad,schedule)
    with pytest.raises(ValueError,match='schedule differs'):m.validate_prefix(p,['2000-01-01'])
    bad=copy.deepcopy(p);bad['archive']['allocations'].reverse();bad['payload_sha256']=hashlib.sha256(m.canonical(bad['archive']).encode()).hexdigest()
    with pytest.raises(ValueError,match='Legacy prefix'):m.validate_prefix(bad,schedule)
    with pytest.raises(ValueError,match='unknown'):m.validate_prefix({**p,'typo':1},schedule)


def test_real_recovered_files_are_plaintext_under_limit_and_match_original_input():
    code='''
import sys,json,hashlib
sys.path.insert(0,sys.argv[1])
from recovered_allocations import PREFIX
from prefix_replay import validate_prefix
from strategy_config import CONFIG
validate_prefix(PREFIX,CONFIG['decision_dates'])
original=json.load(open(sys.argv[2]))
assert original==PREFIX['archive'] and len(original['allocations'])==6
assert sum(len(row['holdings']) for row in original['allocations'])==366
'''
    manifest=json.loads((ROOT/'recovery_patch/manifest.json').read_text())
    # the manifest records its input relative to the folder that holds the pipeline stages
    result=subprocess.run([sys.executable,'-c',code,str(ROOT/'recovery_upload'),manifest['input']],capture_output=True,text=True,
                          cwd=ROOT.parents[2])
    assert result.returncode==0,result.stdout+result.stderr
    assert len(manifest['patch_sha256'])==8
    for name,digest in manifest['patch_sha256'].items():
        data=(ROOT/'recovery_patch'/name).read_bytes();assert hashlib.sha256(data).hexdigest()==digest
        assert data==(ROOT/'recovery_upload'/name).read_bytes() and len(data)<32000
        ast.parse(data)
    for name in ['portfolio.py','ep_math.py','factor_math.py','execution.py','ablation.py','management.py','shadow_ledger.py']:
        assert (ROOT/'recovery_upload'/name).read_bytes()==(ROOT/'ablation'/name).read_bytes()
    source=(ROOT/'recovery_patch/prefix_replay.py').read_text()
    assert 'history[Fundamental]' not in source and 'allocate(' not in source
    main=(ROOT/'recovery_upload/main.py').read_text()
    assert 'if not self._cached_prefix.advance():' in main
    selector=(ROOT/'recovery_upload/selection_engine.py').read_text()
    assert 'if self.algorithm._cached_prefix.owns_next_slot():' in selector
    assert "CONFIG={**CONFIG,'run_mode':'preflight'}" in (ROOT/'recovery_probe.py').read_text()
